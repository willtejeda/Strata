// include/strata/kernels/p100_mmvq_f16.hpp - p100k: FP16 dense mat-vec for Q5_K / Q6_K on the Tesla P100.
#pragma once
#include <cstddef>

namespace strata::kernels {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
inline bool p100_mmvq_f16_on() { return false; }
inline std::size_t p100_mmvq_f16_scratch_bytes(int, int) { return 0; }
inline bool p100_mmvq_f16_prep(const float*, int, int, void*, std::size_t, void*) { return false; }
inline bool p100_mmvq_f16_supported(int, const void*, int, int, int, const void*) { return false; }
inline bool p100_mmvq_f16(int, const void*, float*, int, int, int, const void*, void*) { return false; }
#else
bool p100_mmvq_f16_on();                                  // compute capability 6.0 and not STRATA_P100_MMVQ_F16=0
std::size_t p100_mmvq_f16_scratch_bytes(int max_in, int max_cols);   // device scratch for one prepared input
// convert an input's ncols float columns (stride n_in) to the FP16 form the kernel reads, into scratch
bool p100_mmvq_f16_prep(const float* x, int n_in, int ncols, void* scratch, std::size_t cap, void* stream);
/// True when the prepared-input projection can consume these weights without the q8_1 fallback.
bool p100_mmvq_f16_supported(int ggml_type, const void* weights, int n_in, int n_out, int ncols, const void* scratch);
// y[c * n_out + row] = W[row] . x[c] for the input prepared in scratch; false: not handled (use the q8_1 path)
bool p100_mmvq_f16(int ggml_type, const void* weights, float* y, int n_in, int n_out, int ncols, const void* scratch,
                   void* stream);
#endif
}  // namespace strata::kernels
