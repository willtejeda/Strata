#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace strata::inkling {

// All tensors and scratch are device-resident. Scratch must be CUDA-allocation
// aligned and at least moe_scratch_bytes(rows) bytes, and remain live until the
// stream finishes. Concurrent calls must use distinct scratch and output.
// rows is in [0, 1048560]. An empty call does not access any pointer.
// gate_up is native GGML Q2_K (gu_type=10) or Q3_K (gu_type=11), laid
// out [128][2304][2304], with gate rows followed by up rows per expert.
// down is native GGML Q4_0 [128][2304][1152]. x, router_logits,
// router_bias and out are float32 [rows][2304], [rows][128], [128],
// and [rows][2304], respectively. Tensor pointers must not alias output or
// scratch. Inputs must be finite; unsupported sizes/types throw std::invalid_argument.
// Enqueues work on stream without synchronizing; CUDA errors are asynchronous.
std::size_t moe_scratch_bytes(int max_rows);
void moe(const float* x, const float* router_logits, const float* router_bias,
         const void* gate_up, int gu_type, const void* down, float* out,
         void* scratch, int rows, cudaStream_t stream);

}  // namespace strata::inkling
