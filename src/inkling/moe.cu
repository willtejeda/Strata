#include "moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <math_constants.h>

// GGML block layouts and dequantization formulas follow ggml's MIT-licensed
// ggml-common.h and ggml-quants.c. The expert-grouped tiled GEMM organization
// follows this project's src/kernels/cuda/iq_kernels.cu (MIT).
namespace strata::inkling {
namespace {

constexpr int kExperts = 128;
constexpr int kTop = 8;
constexpr int kWidth = 2304;
constexpr int kHidden = 1152;
constexpr int kTile = 16;
constexpr int kMaxRows = 65535 * kTile;

struct Q2K {
    std::uint8_t scales[16];
    std::uint8_t qs[64];
    __half d;
    __half dmin;
};
struct Q3K {
    std::uint8_t hmask[32];
    std::uint8_t qs[64];
    std::uint8_t scales[12];
    __half d;
};
struct Q4_0 {
    __half d;
    std::uint8_t qs[16];
};
static_assert(sizeof(Q2K) == 84, "GGML Q2_K block layout");
static_assert(sizeof(Q3K) == 110, "GGML Q3_K block layout");
static_assert(sizeof(Q4_0) == 18, "GGML Q4_0 block layout");

__device__ __forceinline__ float sigmoid(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    const float e = expf(value);
    return e / (1.0f + e);
}

// For each row, select on sigmoid(logit) + bias, but retain unbiased
// probabilities for the mixture. The atomically appended slot IDs make the
// expert-major work lists entirely on the GPU without a host-side planner.
__global__ void route(const float* x, const float* logits, const float* bias, int* counts,
                      int* slots, float* weights, __half2* packed, int rows) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const auto* input = x + row*kWidth;
    auto* pairs = packed + row*(kWidth/2);
    for (int i = lane; i < kWidth/2; i += blockDim.x) {
        const int j = i/128*256 + i%128;
        pairs[i] = __floats2half2_rn(input[j],input[j+128]);
    }
    if (lane >= 32) return;
    const int base = row * kExperts;
    float probabilities[4], scores[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + i*32;
        probabilities[i] = sigmoid(logits[base + e]);
        scores[i] = probabilities[i] + bias[e];
    }
    float total = 0.f;
    for (int s = 0; s < kTop; ++s) {
        float value = scores[0];
        int best = lane;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (scores[i] > value) { value = scores[i]; best = lane + 32*i; }
        }
        for (int off = 16; off; off /= 2) {
            const float v = __shfl_down_sync(0xffffffff, value, off);
            const int id = __shfl_down_sync(0xffffffff, best, off);
            if (v > value || (v == value && id < best)) { value = v; best = id; }
        }
        best = __shfl_sync(0xffffffff, best, 0);
        const float prob = __shfl_sync(0xffffffff, probabilities[best/32], best%32);
        if (lane == best%32) scores[best/32] = -CUDART_INF_F;
        if (!lane) {
            const int slot = row * kTop + s;
            total += prob;
            weights[slot] = prob;
            if (rows == 1) slots[s] = best;
            else slots[static_cast<std::size_t>(best)*rows + atomicAdd(counts + best, 1)] = slot;
        }
    }
    if (!lane) {
        const float norm = 8.f / fmaxf(1.e-20f, total);
        for (int s = 0; s < kTop; ++s) weights[row*kTop+s] *= norm;
    }
}


// One warp per output row. Lanes read consecutive packed bytes directly; the
// two 128-weight K-quant stripes share the decode expression in a half2.
__device__ __forceinline__ __half2 kpair(const Q2K& b, int lane, int g) {
    const int q0 = (b.qs[lane] >> (2*g)) & 3;
    const int q1 = (b.qs[lane+32] >> (2*g)) & 3;
    const int s = 2*g + lane/16;
    const int sc0 = b.scales[s], sc1 = b.scales[s+8];
    const __half2 d = __half2half2(b.d), m = __half2half2(__hneg(b.dmin));
    return __hfma2(d, __floats2half2_rn(q0*(sc0&15),q1*(sc1&15)),
                   __hmul2(m, __floats2half2_rn(sc0>>4,sc1>>4)));
}

__device__ __forceinline__ __half2 kpair(const Q3K& b, int lane, int g) {
    const int mask = b.hmask[lane] >> g;
    const int q0 = ((b.qs[lane] >> (2*g)) & 3) - ((mask & 1) ? 0 : 4);
    const int q1 = ((b.qs[lane+32] >> (2*g)) & 3) - ((mask & 16) ? 0 : 4);
    const int s = 2*g + lane/16;
    const int lo = b.scales[s];
    const int hi = b.scales[8 + s%4] >> (2*(s/4));
    const int sc0 = ((lo & 15) | ((hi & 3) << 4)) - 32;
    const int sc1 = ((lo >> 4) | (hi & 48)) - 32;
    return __hmul2(__half2half2(b.d), __floats2half2_rn(sc0*q0, sc1*q1));
}

template<class Quant>
__global__ void gate_up_mv(const __half2* x, const Quant* weights, const int* ids, __half2* hidden) {
    constexpr int blocks = kWidth/256;
    const int slot = blockIdx.y, e = ids[slot];
    const int lane = threadIdx.x % 32, output = blockIdx.x * 8 + threadIdx.x / 32;
    const auto* gw = weights + (e*(2*kHidden)+output)*blocks;
    const auto* uw = gw + kHidden*blocks;
    float g = 0, u = 0;
    for (int b = 0; b < blocks; ++b) {
        __half2 ga = __float2half2_rn(0.f), ua = ga;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 a = x[b*128 + lane + i*32];
            ga = __hfma2(kpair(gw[b],lane,i), a, ga);
            ua = __hfma2(kpair(uw[b],lane,i), a, ua);
        }
        const float2 gf = __half22float2(ga), uf = __half22float2(ua);
        g += gf.x + gf.y;
        u += uf.x + uf.y;
    }
    for (int offset = 16; offset; offset /= 2) {
        g += __shfl_down_sync(0xffffffff, g, offset);
        u += __shfl_down_sync(0xffffffff, u, offset);
    }
    if (!lane) {
        const auto v = __float2half_rn((4.f*tanhf(g*.25f)*sigmoid(g)) * (25.f*tanhf(u*.04f)));
        auto* h = reinterpret_cast<__half*>(hidden + slot*(kHidden/2));
        h[output/32*32 + 2*(output%16) + output%32/16] = v;
    }
}

__global__ void down_mv(const __half2* hidden, const Q4_0* weights, const int* ids, float* out) {
    const int slot = blockIdx.y, e = ids[slot];
    const int lane = threadIdx.x % 32, output = blockIdx.x * 8 + threadIdx.x / 32;
    const Q4_0* w = weights + (e*kWidth+output)*(kHidden/32);
    const __half2* x = hidden + slot*(kHidden/2);
    const int j = lane%16;
    float sum = 0;
    for (int start = 0; start < kHidden/32; start += 12) {
        __half2 acc = __float2half2_rn(0.f);
        #pragma unroll
        for (int i = start+lane/16; i < start+12; i += 2) {
            const int q = w[i].qs[j];
            const auto value = __hmul2(__half2half2(w[i].d), __floats2half2_rn((q&15)-8,(q>>4)-8));
            acc = __hfma2(value,x[i*16+j],acc);
        }
        const float2 a = __half22float2(acc);
        sum += a.x+a.y;
    }
    for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (!lane) out[slot*kWidth+output] = sum;
}

// Each warp owns one output neuron and shares its packed weight decode across
// up to four actual routed rows. Blocks stride over groups so skewed routing
// cannot overflow a fixed per-expert dispatch grid.
template<class Quant>
__global__ void gate_up_grouped(const __half2* x, const Quant* weights, const int* counts,
                                const int* slots, float* hidden, int rows) {
    constexpr int blocks = kWidth / 256;
    constexpr int group = 4;
    const int expert = blockIdx.z;
    const int count = counts[expert];
    const int lane = threadIdx.x % 32;
    const int output = blockIdx.x * 8 + threadIdx.x / 32;
    const Quant* gw = weights + (expert * (2 * kHidden) + output) * blocks;
    const Quant* uw = gw + kHidden * blocks;
    for (int first = blockIdx.y * group; first < count; first += gridDim.y * group) {
        int ids[group];
        float gate[group] = {}, up[group] = {};
        #pragma unroll
        for (int r = 0; r < group; ++r)
            ids[r] = first + r < count ? slots[static_cast<std::size_t>(expert) * rows + first + r] : 0;
        for (int b = 0; b < blocks; ++b) {
            __half2 ga[group], ua[group];
            #pragma unroll
            for (int r = 0; r < group; ++r) ga[r] = ua[r] = __float2half2_rn(0.f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = b*128 + lane + i*32;
                const __half2 g = kpair(gw[b], lane, i);
                const __half2 u = kpair(uw[b], lane, i);
                #pragma unroll
                for (int r = 0; r < group; ++r) {
                    if (first + r < count) {
                        const __half2 a = x[static_cast<std::size_t>(ids[r] / kTop) * (kWidth/2) + j];
                        ga[r] = __hfma2(g, a, ga[r]);
                        ua[r] = __hfma2(u, a, ua[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < group; ++r) {
                const float2 g = __half22float2(ga[r]), u = __half22float2(ua[r]);
                gate[r] += g.x + g.y;
                up[r] += u.x + u.y;
            }
        }
        #pragma unroll
        for (int r = 0; r < group; ++r) {
            for (int offset = 16; offset; offset /= 2) {
                gate[r] += __shfl_down_sync(0xffffffff, gate[r], offset);
                up[r] += __shfl_down_sync(0xffffffff, up[r], offset);
            }
            if (!lane && first + r < count) {
                const float g = gate[r], u = up[r];
                hidden[static_cast<std::size_t>(ids[r]) * kHidden + output] =
                    (4.f * tanhf(g * .25f) * sigmoid(g)) * (25.f * tanhf(u * .04f));
            }
        }
    }
}

__global__ void down_grouped(const float* hidden, const Q4_0* weights, const int* counts,
                             const int* slots, float* out, int rows) {
    constexpr int group = 4;
    const int expert = blockIdx.z;
    const int count = counts[expert];
    const int lane = threadIdx.x % 32;
    const int output = blockIdx.x * 8 + threadIdx.x / 32;
    const Q4_0* w = weights + (expert * kWidth + output) * (kHidden / 32);
    for (int first = blockIdx.y * group; first < count; first += gridDim.y * group) {
        int ids[group];
        float sum[group] = {};
        #pragma unroll
        for (int r = 0; r < group; ++r)
            ids[r] = first + r < count ? slots[static_cast<std::size_t>(expert) * rows + first + r] : 0;
        #pragma unroll 3
        for (int i = lane / 16; i < kHidden / 32; i += 2) {
            const int j = lane % 16;
            const int q = w[i].qs[j];
            const __half2 value = __hmul2(__half2half2(w[i].d),
                                           __floats2half2_rn((q & 15) - 8, (q >> 4) - 8));
            const float2 a = __half22float2(value);
            #pragma unroll
            for (int r = 0; r < group; ++r) {
                if (first + r < count) {
                    const float* input = hidden + static_cast<std::size_t>(ids[r]) * kHidden;
                    sum[r] = fmaf(a.x, input[i * 32 + j], sum[r]);
                    sum[r] = fmaf(a.y, input[i * 32 + j + 16], sum[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < group; ++r) {
            for (int offset = 16; offset; offset /= 2)
                sum[r] += __shfl_down_sync(0xffffffff, sum[r], offset);
            if (!lane && first + r < count)
                out[static_cast<std::size_t>(ids[r]) * kWidth + output] = sum[r];
        }
    }
}

__global__ void combine(const float* expert_out, const float* weights, float* out, int rows) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t size = static_cast<std::size_t>(rows) * kWidth;
    if (index >= size) return;
    const std::size_t row = index / kWidth;
    const int col = index % kWidth;
    float result = 0.0f;
    for (int s = 0; s < kTop; ++s) {
        const std::size_t slot = row * kTop + s;
        result = fmaf(weights[slot], expert_out[slot * kWidth + col], result);
    }
    out[index] = result;
}

}  // namespace

std::size_t moe_scratch_bytes(int max_rows) {
    if (max_rows < 0 || max_rows > kMaxRows) throw std::invalid_argument("inkling moe: invalid row count");
    if (max_rows == 0) return 0;
    const std::size_t rows = static_cast<std::size_t>(max_rows);
    return kExperts * sizeof(int) + rows * kExperts * sizeof(int) +
           rows * kTop * sizeof(float) + rows * kWidth * sizeof(__half) +
           rows * kTop * kHidden * sizeof(float) +
           rows * kTop * kWidth * sizeof(float);
}

void moe(const float* x, const float* router_logits, const float* router_bias,
         const void* gate_up, int gu_type, const void* down, float* out,
         void* scratch, int rows, cudaStream_t stream) {
    (void)moe_scratch_bytes(rows);
    if (rows == 0) return;
    if (gu_type != 10 && gu_type != 11) throw std::invalid_argument("inkling moe: unsupported gate/up type");
    if (!x || !router_logits || !router_bias || !gate_up || !down || !out || !scratch)
        throw std::invalid_argument("inkling moe: null device pointer");
    char* p = static_cast<char*>(scratch);
    int* counts = reinterpret_cast<int*>(p);
    p += kExperts * sizeof(int);
    int* slots = reinterpret_cast<int*>(p);
    p += static_cast<std::size_t>(rows) * kExperts * sizeof(int);
    float* weights = reinterpret_cast<float*>(p);
    p += static_cast<std::size_t>(rows) * kTop * sizeof(float);
    auto* packed = reinterpret_cast<__half2*>(p);
    p += static_cast<std::size_t>(rows) * kWidth * sizeof(__half);
    float* hidden = reinterpret_cast<float*>(p);
    p += static_cast<std::size_t>(rows) * kTop * kHidden * sizeof(float);
    float* expert_out = reinterpret_cast<float*>(p);
    if (rows > 1) {
        const cudaError_t status = cudaMemsetAsync(counts, 0, kExperts * sizeof(int), stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    route<<<rows,256,0,stream>>>(x, router_logits, router_bias, counts, slots, weights, packed, rows);
    if (rows == 1) {
        const dim3 gate_grid(kHidden/8, kTop);
        auto* half_hidden = reinterpret_cast<__half2*>(hidden);
        if (gu_type == 10) gate_up_mv<<<gate_grid,256,0,stream>>>(packed,static_cast<const Q2K*>(gate_up),slots,half_hidden);
        else gate_up_mv<<<gate_grid,256,0,stream>>>(packed,static_cast<const Q3K*>(gate_up),slots,half_hidden);
        down_mv<<<dim3(kWidth/8,kTop),256,0,stream>>>(half_hidden,static_cast<const Q4_0*>(down),slots,expert_out);
        combine<<<(kWidth+255)/256,256,0,stream>>>(expert_out,weights,out,1);
        return;
    }
    // Eight routes per row across 128 experts give rows/16 routes per
    // expert on average. Four routes per block gives rows/64 groups.
    const int groups = (rows + 63) / 64;
    const dim3 gate_grid(kHidden / 8, groups, kExperts);
    if (gu_type == 10) {
        gate_up_grouped<<<gate_grid, 256, 0, stream>>>(
            packed, static_cast<const Q2K*>(gate_up), counts, slots, hidden, rows);
    } else {
        gate_up_grouped<<<gate_grid, 256, 0, stream>>>(
            packed, static_cast<const Q3K*>(gate_up), counts, slots, hidden, rows);
    }
    const dim3 down_grid(kWidth / 8, groups, kExperts);
    down_grouped<<<down_grid, 256, 0, stream>>>(
        hidden, static_cast<const Q4_0*>(down), counts, slots, expert_out, rows);
    const std::size_t elements = static_cast<std::size_t>(rows) * kWidth;
    combine<<<static_cast<unsigned int>((elements + 255) / 256), 256, 0, stream>>>(expert_out, weights, out, rows);
}

}  // namespace strata::inkling
