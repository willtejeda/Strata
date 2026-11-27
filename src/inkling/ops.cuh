// Inkling text forward primitives, single P100. Width and tap count are checked by Pack.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <math_constants.h>
#include <stdexcept>

namespace strata::inkling {

constexpr int width = 2304, vocab = 200058, logits_group = 256, warp_size = 32;

inline __device__ float warp_sum(float x) {
    for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffff, x, s);
    return x;
}

inline __device__ float block_sum(float x) {
    __shared__ float sums[8];
    const int t = threadIdx.x, lane = t % 32;
    x = warp_sum(x);
    if (!lane) sums[t / 32] = x;
    __syncthreads();
    x = warp_sum(lane < blockDim.x / 32 ? sums[lane] : 0.f);
    __syncthreads();
    return x;
}

struct States {
    const float* a[5];
    int n;
};

// Basalt's block-residual mix: per-state RMS, then softmax over states, not channels.
template<int Count>
__global__ void mix_kernel(const States states, const float* queries, const float* scale, float* dst,
                           int rows, int replicas) {
    const int row = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    float* out = dst + (j * rows + row) * width;
    const float* q = queries + j * width;
    float co[Count], scores[Count], max_score = -CUDART_INF_F;
    __shared__ float2 sums[Count][8];
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const float* x = states.a[i] + row * width;
        float ss = 0, dot = 0;
        for (int c = t; c < width; c += blockDim.x) {
            const float v = x[c];
            ss += v*v;
            dot += v*q[c];
        }
        ss = warp_sum(ss);
        dot = warp_sum(dot);
        if (t % 32 == 0) sums[i][t / 32] = {ss, dot};
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const auto local = t%32 < blockDim.x/32 ? sums[i][t%32] : float2{0,0};
        const float r = rsqrtf(warp_sum(local.x) / width + 1e-6f);
        co[i] = r;
        const float s = warp_sum(local.y) * (r * 0.02083333333f);
        max_score = fmaxf(max_score, s);
        scores[i] = s;
    }
    float norm = 0;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        scores[i] = expf(scores[i] - max_score);
        norm += scores[i];
    }
    #pragma unroll
    for (int i = 0; i < Count; ++i) co[i] *= scores[i] / norm;
    for (int c = t; c < width; c += blockDim.x) {
        float v = 0;
        #pragma unroll
        for (int i = 0; i < Count; ++i) v += co[i] * states.a[i][row * width + c];
        out[c] = v;
        for (int k = 1; k < replicas; ++k) out[k*rows*width+c] = v;
    }
    if (scale) {
        float ss = 0;
        for (int c = t; c < width; c += blockDim.x) ss += out[c] * out[c];
        const float r = rsqrtf(block_sum(ss) / width + 1e-6f);
        for (int c = t; c < width; c += blockDim.x) out[c] *= r * scale[c];
    }
}

// Residual depth is a graph invariant. Specialize the small fixed-size sums so
// Pascal keeps each coefficient in registers instead of indexing local memory.
inline void mix(States states, const float* queries, const float* scale, float* dst, int rows,
                int query_heads, cudaStream_t stream, int replicas = 1) {
    const dim3 grid(rows,query_heads);
    switch (states.n) {
        case 1: mix_kernel<1><<<grid,256,0,stream>>>(states,queries,scale,dst,rows,replicas); break;
        case 2: mix_kernel<2><<<grid,256,0,stream>>>(states,queries,scale,dst,rows,replicas); break;
        case 3: mix_kernel<3><<<grid,256,0,stream>>>(states,queries,scale,dst,rows,replicas); break;
        case 4: mix_kernel<4><<<grid,256,0,stream>>>(states,queries,scale,dst,rows,replicas); break;
        case 5: mix_kernel<5><<<grid,256,0,stream>>>(states,queries,scale,dst,rows,replicas); break;
        default: throw std::logic_error("Inkling residual state count");
    }
}

struct NormWeights { const float* a[3]; };

template<class T>
__global__ void rms(const float* src, NormWeights w, T* dst, int rows) {
    const int i = (blockIdx.y * rows + blockIdx.x) * width;
    float ss = 0;
    for (int c = threadIdx.x; c < width; c += blockDim.x) ss += src[i+c] * src[i+c];
    const float r = rsqrtf(block_sum(ss) / width + 1e-6f);
    for (int c = threadIdx.x; c < width; c += blockDim.x) dst[i+c] = static_cast<T>(src[i+c] * r * w.a[blockIdx.y][c]);
}

static __global__ void control_pair(const float* dest, const float* msg, __half* pair, int rows) {
    const int i = (blockIdx.y * rows + blockIdx.x) * width;
    float aa = 0, bb = 0;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        aa += dest[i+c] * dest[i+c];
        bb += msg[i+c] * msg[i+c];
    }
    const float a = rsqrtf(block_sum(aa) / width + 1e-6f);
    const float b = rsqrtf(block_sum(bb) / width + 1e-6f);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        pair[2*i+c] = __float2half_rn(a * dest[i+c]);
        pair[2*i+width+c] = __float2half_rn(b * msg[i+c]);
    }
}

static __global__ void blend(float* dest, const float* msg, const float* gf, int rows, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width * n) return;
    const float* g = gf + 2*(i/width)*width;
    const int c = i % width;
    dest[i] = (1.f - tanhf(g[width+c])) * dest[i] + tanhf(g[c]) * msg[i];
}

// Each thread exclusively owns one channel's history. In-place destination may equal add.
static __global__ void post_conv(const float* x, const float* taps, float* history, const float* add,
                                float* out, int pos, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float a = pos ? history[c] : 0, b = pos ? history[c+width] : 0, d = pos ? history[c+2*width] : 0;
    const float4 w = reinterpret_cast<const float4*>(taps)[c];
    for (int r = 0; r < rows; ++r) {
        const int i = r * width + c;
        const float v = x[i];
        out[i] = (v + (a*w.x + b*w.y + d*w.z + v*w.w)) * 0.4472135954999579f + (add ? add[i] : 0.f);
        a = b; b = d; d = v;
    }
    history[c] = a;
    history[c+width] = b;
    history[c+2*width] = d;
}

static __global__ void cast_half(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

inline __device__ float half_le(const unsigned char* data) {
    return __half2float(__ushort_as_half(data[0] | (unsigned(data[1]) << 8)));
}
struct Projection {
    const void* weight;
    const __half* x;
    float* y;
    int k, n;
    bool q8;
};
struct Projections { Projection item[8]; int n; };

// Dense Q8_0 is unpacked only for prompt cuBLAS. Decode reads the smaller
// native blocks directly and uses the same FP16/half2 dot path.
static __global__ void expand_q8(const unsigned char* w, __half* out, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        const auto* b = w + i/32*34;
        out[i] = __float2half_rn(half_le(b)*static_cast<int8_t>(b[2+i%32]));
    }
}

// One warp per output channel. Merge unrelated projections into one launch, and restore
// FP32 accumulation every eight HFMA2 operations to limit rounding and range loss.
static __global__ void half_mv(Projections ps) {
    constexpr int group = 8;
    int m = group * blockIdx.x;
    int i = 0;
    for (; i < ps.n; ++i) {
        if (m < ps.item[i].n) break;
        m -= (ps.item[i].n + group - 1) / group * group;
    }
    if (i == ps.n) return;
    const auto a = ps.item[i];
    m += threadIdx.x / 32;
    if (m >= a.n) return;
    const int lane = threadIdx.x % 32;
    const auto* weights = a.q8 ? nullptr : static_cast<const __half2*>(a.weight) + m*(a.k/2);
    const auto* q8 = a.q8 ? static_cast<const unsigned char*>(a.weight) + m*(a.k/32*34) : nullptr;
    const auto* x = reinterpret_cast<const __half2*>(a.x);
    float total = 0;
    for (int start = 0; start < a.k / 2; start += 256) {
        __half2 h = __float2half2_rn(0.f);
        if (a.q8) {
            for (int k = start+lane; k < min(start+256,a.k/2); k += 32) {
                const auto* b = q8 + k/16*34;
                const int j = 2*(k%16);
                const auto raw = __floats2half2_rn(static_cast<int8_t>(b[2+j]),static_cast<int8_t>(b[3+j]));
                h = __hfma2(__hmul2(__float2half2_rn(half_le(b)),raw),x[k],h);
            }
        } else {
            for (int k = start+lane; k < min(start+256,a.k/2); k += 32) h = __hfma2(weights[k],x[k],h);
        }
        const float2 f = __half22float2(h);
        total += f.x + f.y;
    }
    total = warp_sum(total);
    if (!lane) a.y[m] = total;
}


// Q5_K GGUF output matrix: 9 blocks of 256 weights per row. Retain packed head in
// VRAM (native Strata p100_mmvq_f16 only enables Q5_K for multi-column K%512==0).
static __global__ void pack_head_input(const float* x, __half2* packed) {
    for (int i = threadIdx.x; i < width/2; i += blockDim.x) {
        const int j = i/32*64+i%32;
        packed[i] = __floats2half2_rn(x[j],x[j+32]);
    }
}

static __global__ void q5_head(const unsigned char* weights, const __half2* x, float* y) {
    const int m = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (m >= vocab) return;
    const auto* w = weights + std::size_t(m) * (width / 256 * 176);
    float result = 0;
    for (int b = 0; b < width / 256; ++b, w += 176) {
        const __half2 d = __float2half2_rn(half_le(w)), dm = __float2half2_rn(-half_le(w+2));
        const auto* s = w+4;
        int high = w[16+lane];
        __half2 sum = __float2half2_rn(0.f);
        #pragma unroll
        for (int g = 0; g < 8; g += 2) {
            const int sc0 = g < 4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
            const int sc1 = g < 4 ? s[g+1]&63 : (s[g+5]&15)|((s[g-3]>>6)<<4);
            const int mn0 = g < 4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
            const int mn1 = g < 4 ? s[g+5]&63 : (s[g+5]>>4)|((s[g+1]>>6)<<4);
            const int bits = w[48+g/2*32+lane];
            const int q0 = (bits&15)|((high&1)<<4), q1 = (bits>>4)|((high&2)<<3);
            high >>= 2;
            const auto v = __hfma2(d,__floats2half2_rn(sc0*q0,sc1*q1),
                                   __hmul2(dm,__floats2half2_rn(mn0,mn1)));
            sum = __hfma2(v,x[b*128+g/2*32+lane],sum);
        }
        const float2 f = __half22float2(sum);
        result += f.x + f.y;
    }
    result = warp_sum(result);
    if (!lane) y[m] = 30.f * tanhf(result / 30.f);
}

constexpr int shortlist = 5;
struct Candidate { float logit; int id; };

inline __device__ void insert(Candidate (&a)[shortlist], Candidate x) {
    for (int j = 0; j < shortlist; ++j) {
        if (x.logit > a[j].logit || (x.logit == a[j].logit && x.id < a[j].id)) {
            const auto tmp = a[j];
            a[j] = x;
            x = tmp;
        }
    }
}

static __global__ void ranked(const float* logit, const Candidate* prev, Candidate* out, int n) {
    __shared__ Candidate staged[256][shortlist];
    Candidate top[shortlist];
    for (auto& p : top) p = {-CUDART_INF_F, INT_MAX};
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (prev) {
        for (int k = i; k < n; k += blockDim.x) insert(top, prev[k]);
    } else if (i < n) {
        top[0] = {logit[i], i};
    }
    auto* row = staged[threadIdx.x];
    for (int j = 0; j < shortlist; ++j) row[j] = top[j];
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) {
            for (int j = 0; j < shortlist; ++j) insert(top, staged[threadIdx.x+s][j]);
            for (int j = 0; j < shortlist; ++j) row[j] = top[j];
        }
        __syncthreads();
    }
    if (!threadIdx.x) for (int j = 0; j < shortlist; ++j) out[blockIdx.x*shortlist+j] = top[j];
}

}  // namespace strata::inkling
