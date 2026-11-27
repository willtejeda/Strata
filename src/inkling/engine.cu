// Inkling 2 Mini text model. Loop banking and per-visit cache ownership adapted from
// Basalt (MIT, 9526ba754133146ac84fa0b711b6ac3fe0e71596); see BASALT-LICENSE.
// Model: Infernix Inkling-2-Mini (Apache-2.0). Tensor semantics follow inkling2_loop GGUF.
#include "attention.hpp"
#include "moe.hpp"
#include "ops.cuh"
#include "pack.hpp"

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::inkling {
namespace {

constexpr int layers_count = 24, visits_count = 48, window = 1024, kv_width = 1024, kv_row_bytes = 576;
constexpr int q_width = 3072, rel_width = 384, rank = 64, block = 256;
constexpr int q8_row = width / 32 * 34, results = (vocab + logits_group - 1) / logits_group;
constexpr int ceildiv(int n, int d) { return (n+d-1)/d; }

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(e));
}

struct Gpu {
    cudaStream_t stream{};
    cublasHandle_t blas{};
    std::vector<void*> alloc;
    std::size_t bytes{};
    Gpu() {
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
        if (p.major != 6 || p.minor != 0) throw std::runtime_error("Inkling engine requires sm_60");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
        if (const auto s = cublasCreate(&blas); s != CUBLAS_STATUS_SUCCESS) {
            cudaStreamDestroy(stream);
            check(s, "cublasCreate");
        }
        if (const auto s = cublasSetStream(blas, stream); s != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(blas);
            cudaStreamDestroy(stream);
            check(s, "cublasSetStream");
        }
    }
    ~Gpu() {
        cudaStreamSynchronize(stream);
        cublasDestroy(blas);
        for (void* p : alloc) cudaFree(p);
        cudaStreamDestroy(stream);
    }
    template<class T = unsigned char> T* make(std::size_t n) {
        void* p{};
        check(cudaMalloc(&p, n*sizeof(T)), "cudaMalloc");
        alloc.push_back(p);
        bytes += n*sizeof(T);
        return static_cast<T*>(p);
    }
    template<class T = float> T* copy(Weight w) {
        T* d = make<T>(w.bytes / sizeof(T));
        check(cudaMemcpy(d, w.data, w.bytes, cudaMemcpyHostToDevice), "loading Inkling weights");
        return d;
    }
};

struct Matrix { const void* w{}; int k{}, n{}; bool q8{}; };
struct Control { Matrix down, gf; };
struct Layer {
    Matrix q, k, v, rel, gate, sink, kt, vt, wo;
    const float *qm{}, *km{}, *vm{}, *fn{}, *kconv{}, *vconv{}, *aconv{}, *mconv{}, *rtable{}, *qclip{}, *rclip{};
    const float *ares{}, *mres{}, *msg{}, *route{}, *bias{};
    const unsigned char *gu{}, *dn{};
    int gu_type{};
    Control ctrl[4];
};
struct Cache { void *k, *v; float *kh, *vh, *ah, *mh; int capacity; };

// GGUF Q8_0 has FP16 block scales. Unpacking only the small dense matrices at
// load gives sm_60 half2 decode and cuBLAS prompt GEMM without a per-visit conversion.
void unpack_q8(const unsigned char* p, __half* dst, int n) {
    for (int b = 0; b < n/32; ++b, p += 34) {
        const float d = __half2float(__ushort_as_half(p[0] | (unsigned(p[1]) << 8)));
        for (int i = 0; i < 32; ++i) dst[b*32+i] = __float2half_rn(d * static_cast<int8_t>(p[2+i]));
    }
}

__global__ void embed_q8(const unsigned char* w, const int* ids, float* dst) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (ids) w += std::size_t(ids[r]) * q8_row;
    else w += r*q8_row;
    for (int i = t; i < width; i += blockDim.x) {
        const auto* b = w + i/32*34;
        dst[r*width+i] = half_le(b) * static_cast<int8_t>(b[2+i%32]);
    }
}

// Buffers in a graph walk. Boundaries retain the incoming partial residual until
// later mixes are done. The two mid-core buffers alternate across passes; Bank
// is overwritten only in the last layer, after that layer consumes the old bank.
enum Buffer { H0, H1, Embed, Pre, I12a, I12b, Bank, I18, Buffers };

class Engine {
public:
    Engine(const std::string& path, int context, int batch, bool host_embed, bool compact)
        : pack(path), cap(context), max_rows(batch), embeddings_host(host_embed), compact_dense(compact),
          token_data(host_embed ? batch*q8_row : 0) {
        const auto emb = weight("token_embd.weight", 8, width, 201024);
        emb_host = static_cast<const unsigned char*>(emb.data);
        if (!embeddings_host) emb_device = gpu.copy<unsigned char>(emb);
        head = gpu.copy<unsigned char>(weight("output.weight", 13, width, 201024));
        enorm = vec("token_embd_norm.weight", width);
        hnorm = vec("output_norm.weight", width);
        hquery = vec("output_res_query.weight", width);
        for (int l = 0; l < layers_count; ++l) load(l);
        for (int i = 0; i < visits_count; ++i) {
            const int l = i < 6 ? i : i < 42 ? 6 + (i-6)%12 : i-24;
            Cache& v = cache[i];
            v.capacity = full(l) ? cap : std::min(window, cap) + max_rows;
            const auto bytes = std::size_t(v.capacity) * kv_row_bytes;
            v.k = gpu.make(bytes); v.v = gpu.make(bytes);
            kv_bytes += 2*bytes;
            v.kh = gpu.make<float>(3*kv_width); v.vh = gpu.make<float>(3*kv_width);
            v.ah = gpu.make<float>(3*width); v.mh = gpu.make<float>(3*width);
        }
        for (auto& p : hidden) p = gpu.make<float>(max_rows*width);
        in = gpu.make<float>(3*max_rows*width);
        messages = gpu.make<float>(4*max_rows*width);
        control_low = gpu.make<float>(3*max_rows*rank);
        control_gf = gpu.make<float>(6*max_rows*width);
        half_x = gpu.make<__half>(6*max_rows*width);
        const std::size_t dense_scratch = compact_dense && max_rows > 1 ? width*q_width*sizeof(__half) : 0;
        workspace_bytes = std::max({attention_scratch_bytes(max_rows, cap),
                                    moe_scratch_bytes(max_rows), dense_scratch});
        workspace = gpu.make(workspace_bytes);
        q = gpu.make<float>(max_rows*q_width); gate = gpu.make<float>(max_rows*q_width);
        keys = gpu.make<float>(max_rows*kv_width); values = gpu.make<float>(max_rows*kv_width);
        rel = gpu.make<float>(max_rows*rel_width); sink = gpu.make<float>(max_rows*24);
        kt = gpu.make<float>(max_rows*32); vt = gpu.make<float>(max_rows*32);
        attn = gpu.make<float>(max_rows*q_width); projected = gpu.make<float>(max_rows*width);
        ffn = gpu.make<float>(max_rows*width); route = gpu.make<float>(max_rows*128);
        q8_input = gpu.make(max_rows*q8_row);
        logits = gpu.make<float>(vocab); shortlist_a = gpu.make<Candidate>(results*shortlist);
        shortlist_b = gpu.make<Candidate>(shortlist);
        check(cudaMemGetInfo(&device_free, &device_total), "cudaMemGetInfo");
    }

    void reset() { pos = 0; }

    // A deep bench can cross several Hostler leases without keeping CUDA
    // allocations live between them. This is a local, versioned state file,
    // not a portable model/cache format.
    int checkpoint(const std::string& path, bool load) {
        std::array<std::uint32_t, 6> format{0x314c4b49u, std::uint32_t(cap), std::uint32_t(max_rows),
                                           embeddings_host, compact_dense, std::uint32_t(pos)};
        std::fstream file(path, std::ios::binary | (load ? std::ios::in : std::ios::out | std::ios::trunc));
        if (!file) throw std::runtime_error("cannot open checkpoint " + path);
        auto transfer = [&](void* data, std::size_t size) {
            if (load) file.read(static_cast<char*>(data), size);
            else file.write(static_cast<const char*>(data), size);
            if (!file) throw std::runtime_error("checkpoint I/O failed: " + path);
        };
        if (load) {
            auto expected = format;
            transfer(format.data(), sizeof(format));
            if (!std::equal(expected.begin(), expected.end()-1, format.begin()) ||
                !format.back() || format.back() > static_cast<unsigned>(cap))
                throw std::runtime_error("checkpoint format or context mismatch");
            pos = static_cast<int>(format.back());
        } else {
            if (!pos) throw std::runtime_error("cannot save an empty context");
            transfer(format.data(), sizeof(format));
        }
        std::vector<char> staging(std::min<std::size_t>(pos * std::size_t(kv_row_bytes), 16u << 20));
        auto cache_io = [&](void* pointer, std::size_t bytes) {
            auto* ptr = static_cast<char*>(pointer);
            for (std::size_t offset = 0; offset < bytes;) {
                const auto n = std::min(bytes-offset, staging.size());
                if (!load) check(cudaMemcpy(staging.data(), ptr+offset, n, cudaMemcpyDeviceToHost), "saving KV");
                transfer(staging.data(), n);
                if (load) check(cudaMemcpy(ptr+offset, staging.data(), n, cudaMemcpyHostToDevice), "restoring KV");
                offset += n;
            }
        };
        for (const Cache& c : cache) {
            const auto live = std::size_t(std::min(pos,c.capacity))*kv_row_bytes;
            cache_io(c.k, live);
            cache_io(c.v, live);
            cache_io(c.kh, 3*kv_width*sizeof(float));
            cache_io(c.vh, 3*kv_width*sizeof(float));
            cache_io(c.ah, 3*width*sizeof(float));
            cache_io(c.mh, 3*width*sizeof(float));
        }
        if (load && file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("checkpoint has trailing bytes");
        if (load) check(cudaDeviceSynchronize(), "restoring Inkling checkpoint");
        file.close();
        if (!load && !file) throw std::runtime_error("checkpoint flush failed: " + path);
        return pos;
    }

    void info() const {
        std::cout << "{\"ready\":true,\"context\":" << cap << ",\"chunk\":" << max_rows
                  << ",\"expert_bytes\":" << expert_bytes << ",\"kv_bytes\":" << kv_bytes
                  << ",\"allocated_bytes\":" << gpu.bytes << ",\"workspace_bytes\":" << workspace_bytes
                  << ",\"device_free_bytes\":" << device_free << ",\"device_total_bytes\":" << device_total
                  << ",\"host_embedding\":" << (embeddings_host ? "true" : "false")
                  << ",\"compact_dense\":" << (compact_dense ? "true" : "false") << "}\n" << std::flush;
    }

    using Best = std::array<Candidate, shortlist>;
    Best prefill(const std::vector<int>& ids) {
        if (ids.empty()) throw std::runtime_error("prefill needs at least one token");
        Best best{};
        for (int i = 0, n = static_cast<int>(ids.size()); i < n;) {
            const int rows = std::min(max_rows, n-i);
            if (i+rows == n) best = forward(ids.data()+i, rows, true);
            else forward(ids.data()+i, rows, false);
            i += rows;
            if ((pos / 8192 != (pos - rows) / 8192) && pos > 0) std::cerr << "Inkling position " << pos << '\n';
        }
        return best;
    }
    Best next(int id) { return forward(&id, 1, true); }

private:
    Pack pack;
    const int cap, max_rows;
    const bool embeddings_host, compact_dense;
    Gpu gpu;
    std::vector<unsigned char> token_data;
    int pos = 0;
    std::size_t expert_bytes = 0, kv_bytes = 0, device_free = 0, device_total = 0;
    std::size_t workspace_bytes = 0;
    Layer layers[layers_count];
    Cache cache[visits_count];
    float *hidden[Buffers], *in, *messages, *control_low, *control_gf;
    float *q, *gate, *keys, *values, *rel, *sink, *kt, *vt, *attn, *projected, *ffn, *route, *logits;
    __half* half_x;
    void* workspace;
    Candidate *shortlist_a, *shortlist_b;
    const unsigned char *emb_host{}, *emb_device{}, *head{};
    unsigned char* q8_input;
    const float *enorm, *hnorm, *hquery;

    static bool full(int l) { return (l+1)%6 == 0; }

    Weight weight(const std::string& name, int type, int k, int n=1, int planes=1) {
        const auto w = pack.get(name);
        if (w.type != type || w.cols != k || w.rows != n || w.planes != planes)
            throw std::runtime_error("unexpected shape/type of " + name);
        return w;
    }
    const float* vec(const std::string& name, int k, int n=1) { return gpu.copy(weight(name, 0, k, n)); }

    Matrix matrix(const std::string& name, int type, int k, int n, const std::string& tail = {}) {
        const auto w = weight(name, type, k, n);
        if (compact_dense && type == 8) return {gpu.copy<unsigned char>(w), k, n, true};
        const int total = n*(tail.empty() ? 1 : 2);
        std::vector<__half> a(k*total);
        if (type == 8) {
            unpack_q8(static_cast<const unsigned char*>(w.data), a.data(), k*n);
        } else {
            const auto* p = static_cast<const float*>(w.data);
            std::transform(p, p+k*n, a.data(), [] (float f) { return __float2half_rn(f); });
        }
        if (!tail.empty()) {
            const auto f = weight(tail, 0, k, n);
            const auto* p = static_cast<const float*>(f.data);
            std::transform(p, p+k*n, a.data()+k*n, [] (float x) { return __float2half_rn(x); });
        }
        auto* out = gpu.make<__half>(a.size());
        check(cudaMemcpy(out, a.data(), a.size()*sizeof(__half), cudaMemcpyHostToDevice), "dense weight upload");
        return {out, k, total};
    }
    void load(int i) {
        auto& p = layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        const auto w = [&](const std::string& name) { return b + name + ".weight"; };
        p.q = matrix(w("attn_q"), 8, width, q_width);
        p.k = matrix(w("attn_k"), 8, width, kv_width);
        p.v = matrix(w("attn_v"), 8, width, kv_width);
        p.rel = matrix(w("attn_rel"), 8, width, rel_width);
        p.gate = matrix(w("attn_gate"), 8, width, q_width);
        p.sink = matrix(w("attn_sink_proj"), 0, width, 24);
        p.wo = matrix(w("attn_output"), 8, q_width, width);
        p.kconv = vec(w("attn_k_conv"), 4, kv_width); p.vconv = vec(w("attn_v_conv"), 4, kv_width);
        p.aconv = vec(w("attn_post_conv"), 4, width); p.mconv = vec(w("ffn_post_conv"), 4, width);
        p.qclip = vec(w("attn_q_clip"), 128, 24); p.rclip = vec(w("attn_rel_clip"), 16, 24);
        p.rtable = vec(w("attn_rel_bias"), 16, window);
        if (full(i)) {
            p.qm = vec(w("attn_q_inp_norm"), width); p.km = vec(w("attn_k_inp_norm"), width); p.vm = vec(w("attn_v_inp_norm"), width);
            p.kt = matrix(w("attn_k_conv_proj"), 0, width, 32); p.vt = matrix(w("attn_v_conv_proj"), 0, width, 32);
        } else {
            p.qm = p.km = p.vm = vec(w("attn_norm"), width);
        }
        if (i) p.ares = vec(w("attn_res_query"), width, full(i) ? 3 : 1);
        p.mres = vec(w("ffn_res_query"), width); p.fn = vec(w("ffn_norm"), width);
        p.route = vec(w("ffn_gate_inp"), width, 128); p.bias = vec(b+"exp_probs_b.bias", 128);
        const int gu_type = pack.get(w("ffn_gate_up_exps")).type;
        if (gu_type != 10 && gu_type != 11) throw std::runtime_error("unsupported gate/up quant");
        const auto gu = weight(w("ffn_gate_up_exps"), gu_type, width, 2304, 128);
        const auto dn = weight(w("ffn_down_exps"), 2, 1152, width, 128);
        p.gu = gpu.copy<unsigned char>(gu); p.dn = gpu.copy<unsigned char>(dn); p.gu_type = gu_type;
        expert_bytes += gu.bytes + dn.bytes;
        if (i >= 6 && i < 18) {
            p.msg = vec(w("loop_msg_query"), width, 4);
            constexpr const char* name[] = {"q", "k", "v", "ffn"};
            for (int j = 0; j < 4; ++j) {
                const auto pre = std::string("loop_") + name[j] + "_ctrl_";
                p.ctrl[j].down = matrix(w(pre+"down"), 0, 2*width, rank);
                p.ctrl[j].gf = matrix(w(pre+"gain"), 0, rank, width, w(pre+"forget"));
            }
        }
    }

    Projection op(Matrix m, const __half* x, float* y) { return {m.w, x, y, m.k, m.n, m.q8}; }
    void cast(const float* x, int n) { cast_half<<<ceildiv(n, block), block, 0, gpu.stream>>>(x, half_x, n); }
    void project(int rows, std::initializer_list<Projection> list) {
        if (rows == 1) {
            Projections p{};
            int groups = 0;
            for (auto a : list) if (a.weight) { p.item[p.n++] = a; groups += ceildiv(a.n, 8); }
            half_mv<<<groups, block, 0, gpu.stream>>>(p);
        } else {
            constexpr float one = 1, zero = 0;
            for (auto a : list) if (a.weight) {
                if (a.q8) {
                    const int n = a.k*a.n;
                    auto* expanded = static_cast<__half*>(workspace);
                    expand_q8<<<ceildiv(n,block),block,0,gpu.stream>>>(
                        static_cast<const unsigned char*>(a.weight),expanded,n);
                    a.weight = expanded;
                }
                check(cublasGemmEx(gpu.blas, CUBLAS_OP_T, CUBLAS_OP_N, a.n, rows, a.k, &one,
                                  a.weight, CUDA_R_16F, a.k, a.x, CUDA_R_16F, a.k, &zero,
                                  a.y, CUDA_R_32F, a.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "dense GEMM");
            }
        }
    }
    void controllers(const Layer& l, int rows, int count, int j, float* x, const float* msg) {
        const auto s = gpu.stream;
        control_pair<<<dim3(rows,count), block, 0, s>>>(x, msg, half_x, rows);
        if (count == 1) project(rows, {op(l.ctrl[j].down, half_x, control_low)});
        else project(rows, {op(l.ctrl[0].down, half_x, control_low),
                           op(l.ctrl[1].down, half_x+2*width*rows, control_low+rank*rows),
                           op(l.ctrl[2].down, half_x+4*width*rows, control_low+2*rank*rows)});
        cast(control_low, rank*rows*count);
        if (count == 1) project(rows, {op(l.ctrl[j].gf, half_x, control_gf)});
        else project(rows, {op(l.ctrl[0].gf, half_x, control_gf),
                           op(l.ctrl[1].gf, half_x+rank*rows, control_gf+2*width*rows),
                           op(l.ctrl[2].gf, half_x+2*rank*rows, control_gf+4*width*rows)});
        blend<<<ceildiv(width*rows*count,block), block, 0, s>>>(x, msg, control_gf, rows, count);
    }

    void layer(int l, int visit, int rows, const float* cur, float* out, States& residual,
               const float* bank_mid, const float* bank_out) {
        const auto s = gpu.stream;
        const auto& p = layers[l];
        auto& c = cache[visit];
        const bool all = full(l), loop = bank_mid != nullptr;
        const int streams = all || loop ? 3 : 1;
        if (loop) mix({{bank_out,bank_mid},2}, p.msg, nullptr, messages, rows, 4, s);
        residual.a[residual.n] = cur;
        if (!l) {
            rms<<<rows, block, 0, s>>>(cur, {{p.qm}}, half_x, rows);
        } else {
            States inputs = residual;
            ++inputs.n;
            if (loop && !all) {
                // The three controllers share the SWA mix, not the controlled input.
                mix(inputs, p.ares, nullptr, in, rows, 1, s, streams);
            } else {
                mix(inputs, p.ares, nullptr, in, rows, streams, s);
            }
            if (loop) controllers(p, rows, 3, 0, in, messages);
            rms<<<dim3(rows,streams), block, 0, s>>>(in, {{p.qm,p.km,p.vm}}, half_x, rows);
        }
        auto* xk = half_x + (streams == 1 ? 0 : width*rows);
        auto* xv = half_x + (streams == 1 ? 0 : 2*width*rows);
        project(rows, {op(p.q,half_x,q), op(p.rel,half_x,rel), op(p.gate,half_x,gate), op(p.sink,half_x,sink),
                       op(p.k,xk,keys), op(p.v,xv,values), op(p.kt,xk,kt), op(p.vt,xv,vt)});
        Attention a{};
        a.q=q; a.k=keys; a.v=values; a.rel=rel; a.gate=gate; a.sink=sink;
        a.k_taps=all ? kt : nullptr; a.v_taps=all ? vt : nullptr; a.k_conv=p.kconv; a.v_conv=p.vconv;
        a.q_clip=p.qclip; a.r_clip=p.rclip; a.rel_bias=p.rtable;
        a.key_cache=c.k; a.value_cache=c.v; a.k_history=c.kh; a.v_history=c.vh; a.capacity=c.capacity; a.full=all;
        attention(a, pos, rows, attn, workspace, s, gpu.blas);
        cast(attn, q_width*rows);
        project(rows, {op(p.wo,half_x,projected)});
        const bool boundary = l % 6 == 0;
        post_conv<<<ceildiv(width,block), block, 0, s>>>(projected, p.aconv, c.ah, boundary ? nullptr : cur, out, pos, rows);
        if (boundary) ++residual.n;
        States inputs = residual;
        inputs.a[inputs.n++] = out;
        mix(inputs, p.mres, loop ? nullptr : p.fn, in, rows, 1, s);
        if (loop) {
            controllers(p, rows, 1, 3, in, messages+3*rows*width);
            rms<<<rows, block, 0, s>>>(in, {{p.fn}}, in, rows);
        }
        constexpr float one=1, zero=0;
        check(cublasSgemm(gpu.blas, CUBLAS_OP_T, CUBLAS_OP_N, 128, rows, width, &one,
                          p.route, width, in, width, &zero, route, 128), "FP32 router");
        moe(in, route, p.bias, p.gu, p.gu_type, p.dn, ffn, workspace, rows, s);
        post_conv<<<ceildiv(width,block), block, 0, s>>>(ffn, p.mconv, c.mh, out, out, pos, rows);
    }

    Best forward(const int* ids, int rows, bool want_head) {
        if (rows > cap - pos) throw std::runtime_error("context capacity exceeded");
        for (int r = 0; r < rows; ++r) if (ids[r] < 0 || ids[r] >= vocab) throw std::runtime_error("token out of range");
        const auto s = gpu.stream;
        if (embeddings_host) {
            for (int r = 0; r < rows; ++r) std::copy_n(emb_host+std::size_t(ids[r])*q8_row, q8_row, token_data.data()+r*q8_row);
            check(cudaMemcpyAsync(q8_input, token_data.data(), rows*q8_row, cudaMemcpyHostToDevice, s), "embedding upload");
            embed_q8<<<rows,block,0,s>>>(q8_input, nullptr, in);
        } else {
            check(cudaMemcpyAsync(q8_input, ids, rows*sizeof(int), cudaMemcpyHostToDevice, s), "token upload");
            embed_q8<<<rows,block,0,s>>>(emb_device, reinterpret_cast<const int*>(q8_input), in);
        }
        rms<<<rows,block,0,s>>>(in, {{enorm}}, hidden[Embed], rows);
        int visit = 0;
        Buffer cur = Embed;
        States residual{};
        auto walk = [&](int l, Buffer stop, const float* bm, const float* bo) {
            const Buffer next = stop != Buffers ? stop : cur == H0 ? H1 : H0;
            layer(l, visit++, rows, hidden[cur], hidden[next], residual, bm, bo);
            cur = next;
        };
        for (int l = 0; l < 6; ++l) walk(l, l == 5 ? Pre : Buffers, nullptr, nullptr);
        const auto prelude = residual;
        for (int pass = 0; pass < 3; ++pass) {
            residual = prelude;
            cur = Pre;
            const auto mid = pass%2 ? I12b : I12a;
            const float* bm = pass ? hidden[pass%2 ? I12a : I12b] : nullptr;
            const float* bo = pass ? hidden[Bank] : nullptr;
            for (int l = 6; l < 18; ++l)
                walk(l, l == 11 ? mid : l == 17 ? pass == 2 ? I18 : Bank : Buffers, bm, bo);
        }
        for (int l = 18; l < 24; ++l) walk(l, Buffers, nullptr, nullptr);
        Best best{};
        if (want_head) {
            auto final = residual;
            final.a[final.n++] = hidden[cur];
            for (int i = 0; i < final.n; ++i) final.a[i] += (rows-1)*width;
            mix(final, hquery, hnorm, in, 1, 1, s);
            auto* head_input = reinterpret_cast<__half2*>(half_x);
            pack_head_input<<<1,block,0,s>>>(in, head_input);
            q5_head<<<ceildiv(vocab,8),block,0,s>>>(head, head_input, logits);
            ranked<<<results,logits_group,0,s>>>(logits, nullptr, shortlist_a, vocab);
            ranked<<<1,logits_group,0,s>>>(nullptr, shortlist_a, shortlist_b, results*shortlist);
            check(cudaMemcpyAsync(best.data(), shortlist_b, sizeof(best), cudaMemcpyDeviceToHost, s), "sampling shortlist");
        }
        check(cudaGetLastError(), "Inkling forward launch");
        check(cudaStreamSynchronize(s), "Inkling forward");
        pos += rows;
        if (want_head && !std::isfinite(best[0].logit)) throw std::runtime_error("nonfinite output logits");
        return best;
    }
};

int number(const char* p, int low, int high) {
    int val = 0;
    std::string s(p);
    const auto ret = std::from_chars(s.data(), s.data()+s.size(), val);
    if (ret.ec != std::errc() || ret.ptr != s.data()+s.size() || val < low || val > high)
        throw std::runtime_error("invalid numeric option: " + s);
    return val;
}
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point from, Clock::time_point to) { return std::chrono::duration<double,std::milli>(to-from).count(); }
}  // namespace
}  // namespace strata::inkling

int main(int argc, char** argv) {
    using namespace strata::inkling;
    int context = 262144, chunk = 32;
    bool host_embed = false, compact = false;
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "usage: strata-inkling PACK [--context N] [--chunk N] [--host-embedding] [--compact-dense]\n"
                     "stdin: reset | generate <predict> <ignore-eos:0|1> <id> [<id> ...] | save/restore <checkpoint>\n"
                     "generate appends tokens to this session; output is one JSON line per request.\n";
        return argc < 2;
    }
    try {
        for (int a = 2; a < argc; ++a) {
            const std::string arg = argv[a];
            if (arg == "--context" && a+1 < argc) context = number(argv[++a],1,1048576);
            else if (arg == "--chunk" && a+1 < argc) chunk = number(argv[++a],1,128);
            else if (arg == "--host-embedding") host_embed = true;
            else if (arg == "--compact-dense") compact = true;
            else throw std::runtime_error("unknown/incomplete option " + arg);
        }
        Engine engine(argv[1], context, chunk, host_embed, compact);
        engine.info();
        int pos = 0;
        std::string line;
        while (std::getline(std::cin,line)) {
            if (line == "reset") {
                engine.reset(); pos = 0;
                std::cout << "{\"reset\":true}\n" << std::flush;
                continue;
            }
            std::istringstream in(line);
            std::string cmd;
            int n = 0, ignore = 0;
            in >> cmd;
            if (cmd == "save" || cmd == "restore") {
                std::string path, extra;
                if (!(in >> std::quoted(path)) || path.empty() || (in >> extra))
                    throw std::runtime_error("invalid checkpoint request");
                pos = engine.checkpoint(path, cmd == "restore");
                std::cout << "{\"position\":" << pos << "}\n" << std::flush;
                continue;
            }
            if (cmd != "generate" || !(in >> n >> ignore) || n < 1 || n > context || (ignore != 0 && ignore != 1))
                throw std::runtime_error("invalid generate request");
            std::vector<int> ids;
            for (int token; in >> token;) ids.push_back(token);
            if (!in.eof() || ids.empty() || ids.size() > std::size_t(context-pos) || n-1 > context-pos-static_cast<int>(ids.size()))
                throw std::runtime_error("invalid prompt or request exceeds context");
            std::vector<Engine::Best> reply;
            reply.reserve(n);
            const auto start = Clock::now();
            auto best = engine.prefill(ids);
            const auto mid = Clock::now();
            for (int i = 0; i < n; ++i) {
                if (i) best = engine.next(best[0].id);
                reply.push_back(best);
                if (!ignore && best[0].id == 200006) break;
            }
            const auto end = Clock::now();
            pos += static_cast<int>(ids.size()+reply.size()-1);
            std::cout << "{\"position\":" << pos << ",\"prompt_n\":" << ids.size()
                      << ",\"prompt_ms\":" << ms(start,mid) << ",\"predicted_n\":" << reply.size()
                      << ",\"predicted_ms\":" << ms(mid,end) << ",\"top\":[";
            for (std::size_t i = 0; i < reply.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << '[';
                for (int j = 0; j < shortlist; ++j) {
                    if (j) std::cout << ',';
                    std::cout << '[' << reply[i][j].id << ',' << reply[i][j].logit << ']';
                }
                std::cout << ']';
            }
            std::cout << "]}\n" << std::flush;
        }
    } catch (const std::exception& e) {
        std::cerr << "strata-inkling: " << e.what() << '\n';
        return 1;
    }
}
