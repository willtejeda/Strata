#pragma once

#include <cstddef>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

namespace strata::inkling {

// All tensors and scratch reside on the device. Cache cells contain 32 native
// GGML Q4_0 blocks (576 bytes), one cell per position, indexed modulo capacity.
// Histories contain the last three *unconvolved* rows, oldest first; positions
// before zero are treated as zero. Each attention layer owns its own caches and
// histories. Calls updating the same state must be ordered on the same stream.
struct Attention {
    const float *q, *k, *v, *rel, *gate, *sink;
    const float *k_taps, *v_taps, *k_conv, *v_conv;
    const float *q_clip, *r_clip, *rel_bias;
    void *key_cache, *value_cache;
    float *k_history, *v_history;
    int capacity;
    bool full;
};

// context bounds the total sequence length, and max_rows bounds any call.
// Scratch need only be float-aligned. SWA capacity must be at least
// min(1024, context) + max_rows; full-attention capacity must cover context.
size_t attention_scratch_bytes(int max_rows, int context);

// rows are consecutive positions [pos, pos + rows); all inputs are contiguous
// in the layouts described by the model. Dynamic taps are null for SWA.
// Enqueues all work asynchronously on stream; out is [rows][24][128].
// handle must use stream and host pointer mode (2026-11-27).
void attention(const Attention& a, int pos, int rows, float* out, void* scratch,
               cudaStream_t stream, cublasHandle_t handle);

} // namespace strata::inkling
