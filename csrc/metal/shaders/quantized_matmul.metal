// The affine-quantized matmul kernels quantized_matmul.cpp dispatches: MLX v0.33.0's own kernels
// (csrc/metal/shaders/mlx, MIT), instantiated only for what ops.h accepts. Host names follow
// mlx/backend/metal/kernels/quantized.metal and steel_gemm_splitk.metal at
// e3bfb83227c593f289824ee011d1e13e1f44ceb7, so a name here is the name MLX's dispatch builds.
//
// Instantiated: activation and scale type half or bfloat, group 32/64/128, bits 4/8, unbatched.
// Not instantiated: float32 activations, bits 2/3/5/6, the batched and gather variants, the
// qvm (x * W, untransposed) kernels and the M5 neural-accelerator (quantized_nax.h) kernels.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h"

// affine_qmv_quad: K == D, D in {64, 128}. quantized.metal instantiate_qmv_quad.
#define tnd_qmv_quad(type, gs, bits, d) \
  instantiate_kernel("affine_qmv_quad_" #type "_gs_" #gs "_b_" #bits "_d_" #d "_batch_0", \
                     affine_qmv_quad, type, gs, bits, d, false)

// affine_qmv_fast / affine_qmv, 4 results per simdgroup. quantized.metal instantiate_qmv.
#define tnd_qmv(name, type, gs, bits, pr) \
  instantiate_kernel(#name "_" #type "_gs_" #gs "_b_" #bits "_hgs_0_batch_0_pr_" #pr "_r_4", \
                     name, type, gs, bits, false, false, pr, 4)

// affine_qmv_wide: nv vectors per threadgroup, 8 K lanes. quantized.metal instantiate_qmv_wide.
#define tnd_qmv_wide(type, gs, bits, nv) \
  instantiate_kernel("affine_qmv_wide_" #type "_gs_" #gs "_b_" #bits "_hgs_0_nv_" #nv "_kl_8_batch_0", \
                     affine_qmv_wide, type, gs, bits, false, nv, 8, false)

// affine_qmv_mma. quantized.metal instantiate_qmv_mma.
#define tnd_qmv_mma(type, gs, bits, wk, bn, tm) \
  instantiate_kernel("affine_qmv_mma_" #type "_gs_" #gs "_b_" #bits "_hgs_0_wk_" #wk "_bn_" #bn "_tm_" #tm, \
                     affine_qmv_mma, type, gs, bits, false, wk, bn, tm)

// affine_qmm_t and affine_qmm_t_splitk, 32 x 32 x 32 tiles. quantized.metal instantiate_qmm.
#define tnd_qmm(name, type, gs, bits, aligned) \
  instantiate_kernel(#name "_" #type "_gs_" #gs "_b_" #bits "_hgs_0_alN_" #aligned "_batch_0_bm_32_bn_32", \
                     name, type, gs, bits, false, aligned, false, 32, 32, 32)

#define tnd_quantized(type, gs, bits)                \
  tnd_qmv_quad(type, gs, bits, 64)                   \
  tnd_qmv_quad(type, gs, bits, 128)                  \
  tnd_qmv(affine_qmv_fast, type, gs, bits, 0)        \
  tnd_qmv(affine_qmv_fast, type, gs, bits, 1)        \
  tnd_qmv(affine_qmv, type, gs, bits, 0)             \
  tnd_qmv_wide(type, gs, bits, 2)                    \
  tnd_qmv_wide(type, gs, bits, 3)                    \
  tnd_qmv_wide(type, gs, bits, 4)                    \
  tnd_qmv_wide(type, gs, bits, 5)                    \
  tnd_qmv_wide(type, gs, bits, 6)                    \
  tnd_qmv_wide(type, gs, bits, 7)                    \
  tnd_qmv_wide(type, gs, bits, 8)                    \
  tnd_qmv_mma(type, gs, bits, 4, 16, 1)              \
  tnd_qmv_mma(type, gs, bits, 4, 16, 2)              \
  tnd_qmv_mma(type, gs, bits, 4, 32, 1)              \
  tnd_qmm(affine_qmm_t, type, gs, bits, 0)           \
  tnd_qmm(affine_qmm_t, type, gs, bits, 1)           \
  tnd_qmm(affine_qmm_t_splitk, type, gs, bits, 0)    \
  tnd_qmm(affine_qmm_t_splitk, type, gs, bits, 1)

#define tnd_quantized_bits(type, gs) \
  tnd_quantized(type, gs, 4)         \
  tnd_quantized(type, gs, 8)

#define tnd_quantized_groups(type) \
  tnd_quantized_bits(type, 32)     \
  tnd_quantized_bits(type, 64)     \
  tnd_quantized_bits(type, 128)

tnd_quantized_groups(float16_t)
tnd_quantized_groups(bfloat16_t)

// Sums the float split-K partials into the output type. steel_gemm_splitk.metal instantiate_accum.
instantiate_kernel("steel_gemm_splitk_accum_float16_float32", gemm_splitk_accum, float, half)
instantiate_kernel("steel_gemm_splitk_accum_bfloat16_float32", gemm_splitk_accum, float, bfloat16_t)
// clang-format on

// out[m, n] += bias[n], quantized_matmul's additive bias. Not MLX's: its QuantizedLinear adds with a generic op.
template <typename T, typename B>
[[kernel]] void add_bias_rows(device T *out [[buffer(0)]], device const B *bias [[buffer(1)]],
                              uint2 pos [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const size_t i = size_t(pos.y) * grid.x + pos.x;
  out[i] = T(float(out[i]) + float(bias[pos.x]));
}

#define tnd_add_bias(type)                                                 \
  instantiate_kernel("add_bias_" #type "_f16", add_bias_rows, type, half)  \
  instantiate_kernel("add_bias_" #type "_bf16", add_bias_rows, type, bfloat) \
  instantiate_kernel("add_bias_" #type "_f32", add_bias_rows, type, float)

tnd_add_bias(float16_t)
tnd_add_bias(bfloat16_t)
