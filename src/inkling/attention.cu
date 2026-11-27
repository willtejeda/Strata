#include "attention.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// Model equations: Basalt Inkling2 (MIT), src/models/inkling2/kernels/prep.cuh,
// and llama.cpp Inkling2 graph (MIT), src/models/inkling2.cpp. The cache uses
// the native llama.cpp/GGML Q4_0 block layout and quantization convention.
namespace strata::inkling {
namespace {

constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kDim = 128;
constexpr int kRelDim = 16;
constexpr int kWidth = kHeads * kDim;
constexpr int kKvWidth = kKvHeads * kDim;
constexpr int kRelWidth = kHeads * kRelDim;
constexpr int kSegment = 128;
constexpr int kWarps = 8;
constexpr int kPartial = kDim + 2;
// Bounded far-prefix GEMM tiles, 2026-11-27. Each KV head serves three Q heads.
constexpr int kQueryTile = 128;
constexpr int kKeyTile = 2048;

struct Q4Block {
    __half d;
    unsigned char qs[16];
};
static_assert(sizeof(Q4Block) == 18, "GGML Q4_0 block size");

__device__ float prior(const float *input, const float *history, int row,
                       int lag, int channel, int pos) {
    const int r = row - lag;
    if (pos + r < 0) return 0.0f;
    return r >= 0 ? input[static_cast<size_t>(r) * kKvWidth + channel]
                  : history[(3 + r) * kKvWidth + channel];
}

__device__ void quantize_warp(const float *values, Q4Block *dst, int lane) {
    float value = values[lane];
    float best = value;
    float magnitude = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, best, offset);
        const float other_mag = __shfl_down_sync(0xffffffffu, magnitude, offset);
        if (other_mag > magnitude) {
            best = other;
            magnitude = other_mag;
        }
    }
    const float maximum = __shfl_sync(0xffffffffu, best, 0);
    const float d = maximum / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lane == 0) dst->d = __float2half_rn(d);
    if (lane < 16) {
        int lo = __float2int_rz(values[lane] * id + 8.5f);
        int hi = __float2int_rz(values[lane + 16] * id + 8.5f);
        lo = lo < 15 ? lo : 15;
        hi = hi < 15 ? hi : 15;
        dst->qs[lane] = static_cast<unsigned char>(lo | (hi << 4));
    }
}

__global__ void prepare_kv(Attention a, int pos, int rows) {
    const int row = blockIdx.x / kKvHeads;
    const int head = blockIdx.x % kKvHeads;
    if (row >= rows) return;
    const int c = threadIdx.x;
    const int channel = head * kDim + c;
    __shared__ float ks[kDim];
    __shared__ float vs[kDim];
    __shared__ float kr[kDim];
    __shared__ float vr[kDim];
    float k = 0.0f, v = 0.0f;
    for (int lag = 0; lag < 4; ++lag) {
        const float pk = prior(a.k, a.k_history, row, lag, channel, pos);
        const float pv = prior(a.v, a.v_history, row, lag, channel, pos);
        k += pk * a.k_conv[channel * 4 + 3 - lag];
        v += pv * a.v_conv[channel * 4 + 3 - lag];
        if (a.full) {
            k += pk * a.k_taps[static_cast<size_t>(row) * 32 + head * 4 + lag];
            v += pv * a.v_taps[static_cast<size_t>(row) * 32 + head * 4 + lag];
        }
    }
    const float divisor = a.full ? (1.0f / 3.0f) : 0.4472135955f;
    k = (k + a.k[static_cast<size_t>(row) * kKvWidth + channel]) * divisor;
    v = (v + a.v[static_cast<size_t>(row) * kKvWidth + channel]) * divisor;
    ks[c] = k;
    vs[c] = v;
    kr[c] = k * k;
    vr[c] = v * v;
    __syncthreads();
    for (int stride = kDim / 2; stride; stride >>= 1) {
        if (c < stride) {
            kr[c] += kr[c + stride];
            vr[c] += vr[c + stride];
        }
        __syncthreads();
    }
    const float kscale = 22.6274166f / fmaxf(22.6274166f, sqrtf(kr[0]));
    const float vscale = rsqrtf(vr[0] / kDim + 1.0e-6f);
    ks[c] *= kscale;
    vs[c] *= vscale;
    __syncthreads();
    const int warp = c / 32;
    const int lane = c % 32;
    const size_t block = static_cast<size_t>((pos + row) % a.capacity) * 32 + head * 4 + warp;
    quantize_warp(ks + warp * 32, static_cast<Q4Block *>(a.key_cache) + block, lane);
    quantize_warp(vs + warp * 32, static_cast<Q4Block *>(a.value_cache) + block, lane);
}

__global__ void update_history(Attention a, int pos, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kKvWidth) return;
    float old_k[3], old_v[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        old_k[i] = a.k_history[i * kKvWidth + c];
        old_v[i] = a.v_history[i * kKvWidth + c];
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = rows - 3 + i;
        float k = 0.0f, v = 0.0f;
        if (pos + r >= 0) {
            if (r >= 0) {
                k = a.k[static_cast<size_t>(r) * kKvWidth + c];
                v = a.v[static_cast<size_t>(r) * kKvWidth + c];
            } else {
                k = old_k[3 + r];
                v = old_v[3 + r];
            }
        }
        a.k_history[i * kKvWidth + c] = k;
        a.v_history[i * kKvWidth + c] = v;
    }
}

__global__ void prepare_queries(Attention a, int pos, int rows, float *q, float *r) {
    const int row = blockIdx.x / kHeads;
    const int head = blockIdx.x % kHeads;
    if (row >= rows) return;
    const int c = threadIdx.x;
    __shared__ float qr[kDim], rr[kDim];
    const size_t qi = static_cast<size_t>(row) * kWidth + head * kDim + c;
    const float qv = a.q[qi] * a.q_clip[head * kDim + c];
    float rv = 0.0f;
    if (c < kRelDim) {
        const size_t ri = static_cast<size_t>(row) * kRelWidth + head * kRelDim + c;
        rv = a.rel[ri] * a.r_clip[head * kRelDim + c];
    }
    qr[c] = qv * qv;
    rr[c] = rv * rv;
    __syncthreads();
    for (int stride = kDim / 2; stride; stride >>= 1) {
        if (c < stride) {
            qr[c] += qr[c + stride];
            rr[c] += rr[c + stride];
        }
        __syncthreads();
    }
    float factor = 1.0f;
    if (a.full) factor += 0.1f * logf(fmaxf(1.0f, (pos + row + 1) / 8192.0f));
    q[qi] = qv * (22.6274166f / fmaxf(22.6274166f, sqrtf(qr[0]))) * factor;
    if (c < kRelDim) {
        const size_t ri = static_cast<size_t>(row) * kRelWidth + head * kRelDim + c;
        r[ri] = rv * (8.0f / fmaxf(8.0f, sqrtf(rr[0]))) * factor;
    }
}

__device__ float dequant(const Q4Block *blocks, int channel) {
    const Q4Block &b = blocks[channel / 32];
    const int i = channel % 32;
    const int packed = b.qs[i % 16];
    const int quant = i < 16 ? (packed & 15) : (packed >> 4);
    return __half2float(b.d) * (quant - 8);
}

// Each block reduces a 128-key segment online. Only the compact relative
// table is read; neither a context-sized mask nor an attention matrix exists.
template<int Group=1>
__global__ void attention_segments(Attention a, int pos, int rows, int segments,
                                   int full_first, const float *q, const float *r,
                                   float *partial) {
    const size_t block = blockIdx.x;
    const int segment = block % segments;
    const size_t rh = block / segments;
    const int row = rh / (kHeads/Group);
    const int head = (rh % (kHeads/Group))*Group;
    if (row >= rows) return;
    constexpr int warps = kWarps;
    const int c = threadIdx.x, lane = c % 32, warp = c / 32;
    const int query_pos = pos + row;
    const int first = a.full ? full_first : (query_pos < 1024 ? 0 : query_pos - 1023);
    const int count = query_pos - first + 1;
    const int kvhead = head / 3;
    const size_t qi = (static_cast<size_t>(row) * kHeads + head)*kDim;
    const size_t ri = (static_cast<size_t>(row) * kHeads + head)*kRelDim;
    // A GQA group shares K/V. Keep the three queries, scores and accumulators
    // distinct, but unpack each cached channel once in a deep decode.
    float query[Group][4], rel[Group], m[Group], sum[Group] = {}, acc[Group][4] = {};
    #pragma unroll
    for (int h = 0; h < Group; ++h) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            query[h][i] = q[qi + h*kDim + lane + 32*i]*0.08838834764831845f;
        rel[h] = lane < kRelDim ? r[ri + h*kRelDim + lane] : 0.f;
        m[h] = -CUDART_INF_F;
    }
    for (int j = segment*kSegment+warp; j < min((segment+1)*kSegment,count); j += warps) {
        const int key_pos = first+j, distance = query_pos-key_pos;
        const size_t kv = static_cast<size_t>(a.full ? key_pos : key_pos%a.capacity)*32 + kvhead*4;
        const Q4Block* kb = static_cast<const Q4Block*>(a.key_cache) + kv;
        const Q4Block* vb = static_cast<const Q4Block*>(a.value_cache) + kv;
        float kk[4], vv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kk[i] = dequant(kb,lane+32*i);
            vv[i] = dequant(vb,lane+32*i);
        }
        const float bias = distance < 1024 && lane < kRelDim ? a.rel_bias[distance*kRelDim+lane] : 0.f;
        #pragma unroll
        for (int h = 0; h < Group; ++h) {
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(query[h][i],kk[i],dot);
            dot += rel[h]*bias;
            for (int offset = 16; offset; offset /= 2) dot += __shfl_down_sync(0xffffffff,dot,offset);
            float previous = 0.f, weight = 0.f;
            if (!lane) {
                const float next = fmaxf(m[h],dot);
                previous = sum[h] == 0.f ? 0.f : __expf(m[h]-next);
                weight = __expf(dot-next);
                sum[h] = sum[h]*previous+weight;
                m[h] = next;
            }
            previous = __shfl_sync(0xffffffff,previous,0);
            weight = __shfl_sync(0xffffffff,weight,0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = fmaf(weight,vv[i],acc[h][i]*previous);
        }
    }
    __shared__ float maxima[Group][warps], sums[Group][warps], values[Group][warps][kDim];
    #pragma unroll
    for (int h = 0; h < Group; ++h) {
        if (!lane) { maxima[h][warp] = m[h]; sums[h][warp] = sum[h]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) values[h][warp][lane+32*i] = acc[h][i];
    }
    __syncthreads();
    if (c < kDim) {
        #pragma unroll
        for (int h = 0; h < Group; ++h) {
            float top = -CUDART_INF_F, total = 0.f, value = 0.f;
            #pragma unroll
            for (int i = 0; i < warps; ++i) top = fmaxf(top,maxima[h][i]);
            #pragma unroll
            for (int i = 0; i < warps; ++i) {
                const float scale = sums[h][i] == 0.f ? 0.f : __expf(maxima[h][i]-top);
                total += scale*sums[h][i];
                value = fmaf(scale,values[h][i][c],value);
            }
            float* dst = partial + ((static_cast<size_t>(row)*kHeads+head+h)*segments+segment)*kPartial;
            if (!c) { dst[0] = top; dst[1] = total; }
            dst[2+c] = value;
        }
    }
}

__global__ void merge_segments(Attention a, int rows, int segments,
                               const float *partial, const float *far, float *out) {
    const size_t rh = blockIdx.x;
    const int row = rh / kHeads;
    if (row >= rows) return;
    const int c = threadIdx.x;
    float m = a.sink[rh], sum = 1.0f, acc = 0.0f;
    if (far) {
        const float *src = far + rh * kPartial;
        if (src[1] > 0.0f) {
            const float next = fmaxf(m, src[0]);
            const float old_weight = expf(m - next);
            const float weight = expf(src[0] - next);
            acc = src[2 + c] * weight;
            sum = old_weight + src[1] * weight;
            m = next;
        }
    }
    for (int s = 0; s < segments; ++s) {
        const float *src = partial + (rh * segments + s) * kPartial;
        const float part_sum = src[1];
        if (part_sum > 0.0f) {
            const float next = fmaxf(m, src[0]);
            const float old_weight = expf(m - next);
            const float weight = expf(src[0] - next);
            acc = acc * old_weight + src[2 + c] * weight;
            sum = sum * old_weight + part_sum * weight;
            m = next;
        }
    }
    const size_t i = rh * kDim + c;
    out[i] = (acc / sum) / (1.0f + expf(-a.gate[i]));
}

// The far prefix has neither relative bias nor masking. Dequantize it once
// per KV head and reuse it for all three query heads and the whole row tile.
__global__ void unpack_far(const Attention a, int first, int count, int keycap,
                           __half *keys, __half *values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * kDim) return;
    const int key = i / kDim, c = i % kDim, head = blockIdx.y;
    const size_t src = static_cast<size_t>(first + key) * 32 + head * 4;
    const size_t dst = (static_cast<size_t>(head) * keycap + key) * kDim + c;
    keys[dst] = __float2half_rn(dequant(static_cast<const Q4Block *>(a.key_cache) + src, c));
    values[dst] = __float2half_rn(dequant(static_cast<const Q4Block *>(a.value_cache) + src, c));
}

__global__ void pack_far_queries(const float *q, int colcap, __half *packed) {
    const int rh = blockIdx.x, row = rh / kHeads, head = rh % kHeads;
    const int col = row * 3 + head % 3;
    const size_t dst = (static_cast<size_t>(head / 3) * colcap + col) * kDim + threadIdx.x;
    packed[dst] = __float2half_rn(q[static_cast<size_t>(rh) * kDim + threadIdx.x]
                                   * 0.08838834764831845f);
}

__global__ void init_far(float *far) {
    float *dst = far + static_cast<size_t>(blockIdx.x) * kPartial;
    if (!threadIdx.x) { dst[0] = -CUDART_INF_F; dst[1] = 0.f; }
    dst[2 + threadIdx.x] = 0.f;
}

__global__ void far_softmax(const float *scores, int count, int keycap, int colcap,
                            __half *weights, float *stats) {
    const int col = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(head) * colcap + col) * keycap;
    __shared__ float maxima[256], sums[256];
    float top = -CUDART_INF_F;
    for (int i = tid; i < count; i += 256) top = fmaxf(top, scores[base + i]);
    maxima[tid] = top;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    top = maxima[0];
    float sum = 0.f;
    for (int i = tid; i < count; i += 256) {
        const float weight = __expf(scores[base + i] - top);
        weights[base + i] = __float2half_rn(weight);
        sum += weight;
    }
    sums[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (!tid) {
        const size_t j = (static_cast<size_t>(head) * colcap + col) * 2;
        stats[j] = top;
        stats[j + 1] = sums[0];
    }
}

__global__ void accumulate_far(float *far, const float *stats, const float *products,
                               int colcap) {
    const int rh = blockIdx.x, row = rh / kHeads, head = rh % kHeads;
    const size_t col = static_cast<size_t>(head / 3) * colcap + row * 3 + head % 3;
    float *dst = far + static_cast<size_t>(rh) * kPartial;
    const float old_m = dst[0], old_sum = dst[1];
    const float tile_m = stats[col * 2], tile_sum = stats[col * 2 + 1];
    const float top = fmaxf(old_m, tile_m);
    const float old_weight = old_sum == 0.f ? 0.f : __expf(old_m - top);
    const float weight = __expf(tile_m - top);
    const int c = threadIdx.x;
    const float value = dst[2 + c] * old_weight + products[col * kDim + c] * weight;
    // All threads must read the old maximum and sum before lane zero updates them.
    __syncthreads();
    dst[2 + c] = value;
    if (!c) { dst[0] = top; dst[1] = old_sum * old_weight + tile_sum * weight; }
}

struct PrefillLayout {
    size_t q, r, partial, far, kv, queries, scores, weights, products, stats, total;
    int rowcap, keycap, colcap;
    PrefillLayout(int rows, int context) {
        rowcap = rows < kQueryTile ? rows : kQueryTile;
        keycap = context < kKeyTile ? context : kKeyTile;
        colcap = rowcap * 3;
        const int near_keys = context < 1024 + rowcap - 1 ? context : 1024 + rowcap - 1;
        const size_t segments = (near_keys + kSegment - 1) / kSegment;
        q = static_cast<size_t>(rowcap) * kWidth;
        r = static_cast<size_t>(rowcap) * kRelWidth;
        partial = static_cast<size_t>(rowcap) * kHeads * segments * kPartial;
        far = static_cast<size_t>(rowcap) * kHeads * kPartial;
        kv = static_cast<size_t>(kKvHeads) * keycap * kDim / 2;
        queries = static_cast<size_t>(kKvHeads) * colcap * kDim / 2;
        scores = static_cast<size_t>(kKvHeads) * keycap * colcap;
        weights = scores / 2;
        products = static_cast<size_t>(kKvHeads) * colcap * kDim;
        stats = static_cast<size_t>(kKvHeads) * colcap * 2;
        total = q + r + partial + far + 2 * kv + queries + scores + weights + products + stats;
    }
};

void check_blas(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

} // namespace

size_t attention_scratch_bytes(int max_rows, int context) {
    if (max_rows <= 0 || context <= 0) return 0;
    const size_t segments = (static_cast<size_t>(context) + kSegment - 1) / kSegment;
    const size_t limit = std::numeric_limits<size_t>::max() / sizeof(float);
    if (segments > (limit - kWidth - kRelWidth) / (kHeads * kPartial)) return 0;
    const size_t decode = kWidth + kRelWidth + kHeads * segments * kPartial;
    const size_t prefill = max_rows > 1 ? PrefillLayout(max_rows, context).total : 0;
    return std::max(decode, prefill) * sizeof(float);
}

void attention(const Attention &a, int pos, int rows, float *out, void *scratch,
               cudaStream_t stream, cublasHandle_t handle) {
    if (rows <= 0) return;
    const int available = pos + rows;
    prepare_kv<<<rows * kKvHeads, kDim, 0, stream>>>(a, pos, rows);
    update_history<<<(kKvWidth + 255) / 256, 256, 0, stream>>>(a, pos, rows);

    float *base = static_cast<float *>(scratch);
    if (rows == 1) {
        const int keys = a.full ? available : std::min(available, 1024);
        const int segments = static_cast<int>((static_cast<size_t>(keys) + kSegment - 1) / kSegment);
        float *q = base;
        float *r = q + kWidth;
        float *partial = r + kRelWidth;
        prepare_queries<<<kHeads, kDim, 0, stream>>>(a, pos, 1, q, r);
        if (a.full && keys > 4096) {
            attention_segments<3><<<kKvHeads * segments,kWarps*32,0,stream>>>(
                a,pos,1,segments,0,q,r,partial);
        } else {
            attention_segments<><<<kHeads * segments,kWarps*32,0,stream>>>(
                a,pos,1,segments,0,q,r,partial);
        }
        merge_segments<<<kHeads, kDim, 0, stream>>>(a, 1, segments, partial, nullptr, out);
        return;
    }

    // 2026-11-27: bounded tiles keep the bias-free common prefix on GEMM,
    // while the relative band and the tile's causal fringe use the warp path.
    const PrefillLayout layout(rows, available);
    float *q = base;
    float *r = q + layout.q;
    float *partial = r + layout.r;
    float *far = partial + layout.partial;
    __half *keys = reinterpret_cast<__half *>(far + layout.far);
    __half *values = reinterpret_cast<__half *>(far + layout.far + layout.kv);
    __half *queries = reinterpret_cast<__half *>(far + layout.far + 2 * layout.kv);
    float *scores = far + layout.far + 2 * layout.kv + layout.queries;
    __half *weights = reinterpret_cast<__half *>(scores + layout.scores);
    float *products = scores + layout.scores + layout.weights;
    float *stats = products + layout.products;
    const float one = 1.f, zero = 0.f;
    const long long kv_stride = static_cast<long long>(layout.keycap) * kDim;
    const long long query_stride = static_cast<long long>(layout.colcap) * kDim;
    const long long score_stride = static_cast<long long>(layout.keycap) * layout.colcap;

    for (int start = 0; start < rows;) {
        const int n = std::min(layout.rowcap, rows - start);
        const int tile_pos = pos + start;
        const int far_end = a.full ? std::max(0, tile_pos - 1023) : 0;
        const int near_count = a.full ? tile_pos + n - far_end : std::min(1024, tile_pos + n);
        const int segments = (near_count + kSegment - 1) / kSegment;
        Attention tile = a;
        tile.q += static_cast<size_t>(start) * kWidth;
        tile.rel += static_cast<size_t>(start) * kRelWidth;
        tile.gate += static_cast<size_t>(start) * kWidth;
        tile.sink += static_cast<size_t>(start) * kHeads;
        prepare_queries<<<n * kHeads, kDim, 0, stream>>>(tile, tile_pos, n, q, r);

        if (far_end) {
            const int cols = n * 3;
            init_far<<<n * kHeads, kDim, 0, stream>>>(far);
            pack_far_queries<<<n * kHeads, kDim, 0, stream>>>(q, layout.colcap, queries);
            for (int first = 0; first < far_end;) {
                const int count = std::min(layout.keycap, far_end - first);
                const dim3 unpack_grid((count * kDim + 255) / 256, kKvHeads);
                unpack_far<<<unpack_grid, 256, 0, stream>>>(a, first, count, layout.keycap, keys, values);
                check_blas(cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, count, cols, kDim, &one,
                    keys, CUDA_R_16F, kDim, kv_stride,
                    queries, CUDA_R_16F, kDim, query_stride, &zero,
                    scores, CUDA_R_32F, layout.keycap, score_stride,
                    kKvHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "far attention scores");
                far_softmax<<<dim3(cols, kKvHeads), 256, 0, stream>>>(
                    scores, count, layout.keycap, layout.colcap, weights, stats);
                check_blas(cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, kDim, cols, count, &one,
                    values, CUDA_R_16F, kDim, kv_stride,
                    weights, CUDA_R_16F, layout.keycap, score_stride, &zero,
                    products, CUDA_R_32F, kDim, query_stride,
                    kKvHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "far attention values");
                accumulate_far<<<n * kHeads, kDim, 0, stream>>>(far, stats, products, layout.colcap);
                first += count;
            }
        }
        attention_segments<><<<static_cast<unsigned int>(static_cast<size_t>(n) * kHeads * segments),
                             kWarps * 32, 0, stream>>>(
            tile, tile_pos, n, segments, far_end, q, r, partial);
        merge_segments<<<n * kHeads, kDim, 0, stream>>>(
            tile, n, segments, partial, far_end ? far : nullptr,
            out + static_cast<size_t>(start) * kWidth);
        start += n;
    }
}

} // namespace strata::inkling
