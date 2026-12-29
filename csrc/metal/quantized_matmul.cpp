// quantized_matmul: out[m, rows] = x[m, cols] * W^T for an MLX affine-quantized W, plus W's additive bias
// when it has one (add_bias_rows, a second dispatch; MLX's QuantizedLinear adds it in a separate op too).
//
// The kernels are MLX v0.33.0's (shaders/quantized_matmul.metal). The choice of kernel per M, N, K,
// bits and chip is a port of mlx/backend/metal/quantized.cpp at e3bfb83227c593f289824ee011d1e13e1f44ceb7
// (QuantizedMatmul::eval_gpu with transpose = true, a 2-D W and a row-contiguous x, mode "affine").
// Each copied threshold names its upstream line as "quantized.cpp:<line>".
//
// Not ported: the M5 neural-accelerator kernels (is_nax_available(), mlx/backend/metal/device.cpp:1099,
// is true from architecture generation 17). This port takes the branches MLX takes when it is built with
// MLX_METAL_NO_NAX, on every chip.
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "csrc/metal/ops.h"

namespace tnd::metal {
namespace {

constexpr const char *kShader = "quantized_matmul.metal";

// The kernels hard-code SIMD_SIZE = 32 (mlx/backend/metal/kernels/quantized.h).
constexpr size_t kSimdSize = 32;

// Split-K needs a float scratch of split_k * M * N values. quantized.cpp:1753 picks
// split_k <= 512 / (ceil(M / 32) * ceil(N / 32)), so split_k * M * N <= 512 * 32 * 32.
constexpr uint64_t kSplitKScratchBytes = uint64_t(512) * 32 * 32 * sizeof(float);

std::string type_string(DType dt) { return dt == DType::kF16 ? "float16_t" : "bfloat16_t"; }

// quantized_utils.h get_pack_factor<bits, 32>, for bits 4 and 8.
int pack_factor(int bits) { return 32 / bits; }

// quantized.cpp:151: the K step of qmv_fast_impl.
int qmv_fast_k_alignment(int bits) { return pack_factor(bits) * (bits == 2 ? 1 : 2) * 32; }

bool is_power_of_2(int v) { return v > 0 && (v & (v - 1)) == 0; }

int ceildiv(int a, int b) { return (a + b - 1) / b; }

// quantized.cpp:89, get_qmv_batch_limit: from this many rows on, a matrix-matrix kernel beats qmv.
// D is K, O is N. `tier` is the last letter of the architecture name ('d' = Ultra).
int qmv_batch_limit(int D, int O, int gen, char tier) {
  if (gen >= 17 && tier != 'd') {
    if (D <= 2048 && O <= 2048) return 33;
    if (D <= 4096 && O <= 4096) return 25;
    return 13;
  }
  if (gen >= 15 && tier != 'd') {
    if (D <= 2048 && O <= 2048) return 13;
    if (D <= 4096 && O <= 4096) return 15;
    return 13;
  }
  if (gen >= 13) {
    if (tier == 'd') {
      if (D <= 2048 && O <= 2048) return 32;
      if (D <= 4096 && O <= 4096) return 18;
      return 12;
    }
    if (D <= 2048 && O <= 2048) return 14;
    if (D <= 4096 && O <= 4096) return 10;
    return (gen == 13 && tier == 's') ? 7 : 6;
  }
  if (tier == 'd') {
    if (D <= 2048 && O <= 2048) return 32;
    if (D <= 4096 && O <= 4096) return 18;
    return 12;
  }
  if (D <= 2048 && O <= 2048) return 18;
  if (D <= 4096 && O <= 4096) return 12;
  return 10;
}

// quantized.cpp:641, use_qmv_mma, the affine and non-NAX branch.
bool use_qmv_mma(const Buffer &x, const QuantMatrix &w, DType dt, int M, int N, int K, int gen, char tier) {
  const bool ultra = tier == 'd';
  const int min_rows = (ultra || gen >= 15) ? 4 : 3;  // quantized.cpp:660
  if (M < min_rows || K % 128 != 0) return false;
  // quantized.cpp:668: aligned vector loads. MLX offsets are in bytes, as Buffer::offset is.
  if (x.offset % (8 * dtype_size(dt)) || w.weight.offset % 16 || w.scales.offset % 2) return false;
  if (ultra && gen >= 15) return N >= 4096 && K >= 4096 && N % 16 == 0;  // quantized.cpp:685
  const int nk_log2 = gen >= 15 ? 20 : 21;                                // quantized.cpp:690
  return N >= 512 && K >= 512 && int64_t(N) * K >= (int64_t(1) << nk_log2) && N % 16 == 0;
}

// mlx/backend/common/utils.cpp:125, get_block_dims_common with pow2 = 10.
Size3 block_dims(int dim0, int dim1, int dim2) {
  int pows[3] = {0, 0, 0};
  int sum = 0;
  while (true) {
    const int presum = sum;
    if (dim0 >= (1 << (pows[0] + 1))) { pows[0]++; sum++; }
    if (sum == 10) break;
    if (dim1 >= (1 << (pows[1] + 1))) { pows[1]++; sum++; }
    if (sum == 10) break;
    if (dim2 >= (1 << (pows[2] + 1))) { pows[2]++; sum++; }
    if (sum == presum || sum == 10) break;
  }
  return {size_t(1) << pows[0], size_t(1) << pows[1], size_t(1) << pows[2]};
}

struct Call {
  MetalContext &ctx;
  Stream &s;
  DType dt;
  Buffer x;
  const QuantMatrix &w;
  Buffer out;
  int M, N, K;
  std::string prefix;  // "_<type>_gs_<g>_b_<bits>"

  Pipeline pipeline(const std::string &name) const {
    Pipeline p = ctx.pipeline(kShader, name);
    if (p.simd_width != kSimdSize)
      throw std::runtime_error("quantized_matmul: " + name + " runs with SIMD width " + std::to_string(p.simd_width) +
                               ", the MLX kernels need " + std::to_string(kSimdSize));
    return p;
  }
  // Buffers 0..4 and the K, N (and M) constants, in the order every kernel here takes them.
  void bind(const Pipeline &p, Buffer y, bool with_m) const {
    s.set_pipeline(p);
    s.set_buffer(w.weight, 0);
    s.set_buffer(w.scales, 1);
    s.set_buffer(w.biases, 2);
    s.set_buffer(x, 3);
    s.set_buffer(y, 4);
    s.set_bytes(&K, sizeof K, 5);
    s.set_bytes(&N, sizeof N, 6);
    if (with_m) s.set_bytes(&M, sizeof M, 7);
  }
};

// quantized.cpp:407, qmv_quad.
void qmv_quad(const Call &c) {
  constexpr int quads_per_simd = 8, results_per_quadgroup = 8;
  const int bn = quads_per_simd * results_per_quadgroup;
  c.bind(c.pipeline("affine_qmv_quad" + c.prefix + "_d_" + std::to_string(c.K) + "_batch_0"), c.out, false);
  c.s.dispatch_threadgroups({size_t(c.M), size_t(ceildiv(c.N, bn)), 1}, {32, 1, 1});
}

// quantized.cpp:465, qmv. The narrow tile (quantized.cpp:492) is for nvfp4 only, so affine keeps 4
// results per simdgroup.
void qmv(const Call &c) {
  const int results_per_simdgroup = 4;
  const int bn = 2 * results_per_simdgroup, bk = 32;
  const bool fast = c.K % qmv_fast_k_alignment(c.w.bits) == 0;
  const bool partial_rows = fast && (c.N % bn != 0);
  const std::string name = std::string(fast ? "affine_qmv_fast" : "affine_qmv") + c.prefix + "_hgs_0_batch_0_pr_" +
                           (partial_rows ? "1" : "0") + "_r_" + std::to_string(results_per_simdgroup);
  c.bind(c.pipeline(name), c.out, false);
  c.s.dispatch_threadgroups({size_t(c.M), size_t(ceildiv(c.N, bn)), 1}, {size_t(bk), 2, 1});
}

// quantized.cpp:552, qmv_wide, affine: up to 8 vectors per threadgroup, 8 K lanes, 2 simdgroups.
void qmv_wide(const Call &c) {
  const int tile_cap = 8;
  const int n_tiles = ceildiv(c.M, tile_cap);
  const int vecs_per_tg = ceildiv(c.M, n_tiles);
  const int k_lanes = 8, num_simdgroups = 2;
  const int rows_per_tg = (32 / k_lanes) * num_simdgroups;
  const std::string name = "affine_qmv_wide" + c.prefix + "_hgs_0_nv_" + std::to_string(vecs_per_tg) + "_kl_" +
                           std::to_string(k_lanes) + "_batch_0";
  c.bind(c.pipeline(name), c.out, true);
  c.s.dispatch_threadgroups({size_t(ceildiv(c.M, vecs_per_tg)), size_t(ceildiv(c.N, rows_per_tg)), 1},
                            {32, size_t(num_simdgroups), 1});
}

// quantized.cpp:713, qmv_mma, the affine and non-NAX branch.
void qmv_mma(const Call &c, int gen) {
  const int wk = 4;  // quantized.cpp:737: affine stays at wk 4 on gen 15+.
  const int tm = c.M > 8 ? 2 : 1;
  int bn = 16;
  if (gen < 15 && tm == 1 && c.N % 32 == 0) bn = 32;  // quantized.cpp:742
  const std::string name = "affine_qmv_mma" + c.prefix + "_hgs_0_wk_" + std::to_string(wk) + "_bn_" +
                           std::to_string(bn) + "_tm_" + std::to_string(tm);
  c.bind(c.pipeline(name), c.out, true);
  c.s.dispatch_threadgroups({size_t(c.N / bn), 1, 1}, {32, size_t(wk), 1});
}

// quantized.cpp:1399, qmm with transpose = true, affine (no fp4 half loader): 32 x 32 x 32 tiles.
void qmm(const Call &c) {
  const int wm = 2, wn = 2, bm = 32, bn = 32;
  const bool aligned_n = c.N % bn == 0;
  const std::string name = "affine_qmm_t" + c.prefix + "_hgs_0_alN_" + (aligned_n ? "1" : "0") + "_batch_0_bm_32_bn_32";
  c.bind(c.pipeline(name), c.out, true);
  c.s.dispatch_threadgroups({size_t(ceildiv(c.N, bn)), size_t(ceildiv(c.M, bm)), 1}, {32, size_t(wn), size_t(wm)});
}

// The split-K scratch, one per context. The scratch is retained here as well as by its context, so a
// context created later at the same address finds a live buffer, never a freed one. Apple GPUs have one
// MTLDevice per Mac, so that buffer belongs to the new context's device too.
Buffer split_k_scratch(MetalContext &ctx) {
  static std::mutex mu;
  static std::map<const MetalContext *, Buffer> scratch;
  std::lock_guard<std::mutex> lk(mu);
  auto it = scratch.find(&ctx);
  if (it != scratch.end()) return it->second;
  Buffer b = ctx.allocate(kSplitKScratchBytes);
  if (!b) throw std::runtime_error("quantized_matmul: the device refused the split-K scratch");
  CFRetain(b.handle);
  scratch[&ctx] = b;
  return b;
}

// quantized.cpp:1714, qmm_splitk without the NAX route.
void qmm_splitk(const Call &c) {
  const int bm = 32, bn = 32;
  const int n_tiles = ceildiv(c.N, bn), m_tiles = ceildiv(c.M, bm);
  int split_k = std::max(1, 512 / (n_tiles * m_tiles));  // quantized.cpp:1753: about 512 threadgroups
  const int k_align = c.w.group_size > 32 ? c.w.group_size : 32;
  split_k = std::min(split_k, c.K / k_align);
  while (split_k > 1 && c.K % (split_k * k_align) != 0) split_k--;
  if (split_k <= 1) return qmm(c);

  const int k_partition_size = c.K / split_k;
  const int partition_stride = c.M * c.N;
  const Buffer scratch = split_k_scratch(c.ctx);
  // The scratch is shared by every split-K call on this context. This barrier orders the previous
  // call's accumulate (its last reader) before this call's first write. Streams on one queue are
  // ordered by Metal's hazard tracking of the scratch, a tracked shared buffer.
  c.s.barrier();
  const bool aligned = c.N % 32 == 0;
  const std::string name =
      "affine_qmm_t_splitk" + c.prefix + "_hgs_0_alN_" + (aligned ? "1" : "0") + "_batch_0_bm_32_bn_32";
  c.bind(c.pipeline(name), scratch, true);
  c.s.set_bytes(&k_partition_size, sizeof k_partition_size, 8);
  c.s.set_bytes(&partition_stride, sizeof partition_stride, 9);
  c.s.dispatch_threadgroups({size_t(n_tiles), size_t(m_tiles), size_t(split_k)}, {32, 2, 2});
  c.s.barrier();

  const std::string accum = std::string("steel_gemm_splitk_accum_") + (c.dt == DType::kF16 ? "float16" : "bfloat16") +
                            "_float32";
  c.s.set_pipeline(c.pipeline(accum));
  c.s.set_buffer(scratch, 0);
  c.s.set_buffer(c.out, 1);
  c.s.set_bytes(&split_k, sizeof split_k, 2);
  c.s.set_bytes(&partition_stride, sizeof partition_stride, 3);
  c.s.set_bytes(&c.N, sizeof c.N, 4);
  c.s.dispatch_threads({size_t(c.N), size_t(c.M), 1}, block_dims(c.N, c.M, 1));
}

// quantized.cpp:2411, dispatch_qmv.
void dispatch_qmv(const Call &c, int gen) {
  if ((c.K == 128 || (c.K == 64 && c.w.bits >= 2)) && is_power_of_2(c.w.bits)) return qmv_quad(c);
  // quantized.cpp:546: affine qmv_wide only beats qmv on gen 15+.
  if (c.M >= 2 && gen >= 15) return qmv_wide(c);
  qmv(c);
}

void check(bool ok, const std::string &what) {
  if (!ok) throw std::invalid_argument("quantized_matmul: " + what);
}

const char *bias_tag(DType dt) {
  check(dt == DType::kF16 || dt == DType::kBF16 || dt == DType::kF32, "bias_dtype must be f16, bf16 or f32");
  return dt == DType::kF16 ? "f16" : dt == DType::kBF16 ? "bf16" : "f32";
}

// out[m, N] += w.bias [N]. The barrier orders it after the matmul that wrote out.
void add_bias(const Call &c, const Pipeline &p) {
  c.s.barrier();
  c.s.set_pipeline(p);
  c.s.set_buffer(c.out, 0);
  c.s.set_buffer(c.w.bias, 1);
  c.s.dispatch_threads({size_t(c.N), size_t(c.M)}, {std::min(p.max_threads, size_t(c.N))});
}

// mode kMxfp4: FP4 E2M1 weights and one power-of-two byte scale per 32 columns of a row. The kernels are
// MLX's (shaders/experts.metal). Few rows run as matrix-vector products, more as 32 x 32 x 32 tiles.
void mxfp4_matmul(MetalContext &ctx, Stream &s, DType dt, Buffer x, int m, const QuantMatrix &w, Buffer out) {
  check(dt == DType::kF16 || dt == DType::kBF16, "activation type must be kF16 or kBF16");
  check(w.bits == 4 && w.group_size == 32, "MXFP4 is 4 bits with group_size 32, got " + std::to_string(w.bits) +
                                               " and " + std::to_string(w.group_size));
  check(w.rows > 0 && w.cols > 0, "rows and cols must be positive, got " + std::to_string(w.rows) + " x " +
                                      std::to_string(w.cols));
  check(w.cols % 32 == 0, "cols " + std::to_string(w.cols) + " is not a multiple of group_size 32");
  check(m >= 0, "m must not be negative, got " + std::to_string(m));
  check(w.weight && w.scales, "weight and scales must be set");
  check(!w.biases, "MXFP4 has no quantization biases");
  uint32_t bias_kind = 0;  // load_float's code in experts.metal
  if (w.bias) {
    check(w.bias_dtype == DType::kF16 || w.bias_dtype == DType::kBF16 || w.bias_dtype == DType::kF32,
          "bias dtype must be a float type");
    bias_kind = w.bias_dtype == DType::kF16 ? 1 : w.bias_dtype == DType::kBF16 ? 2 : 3;
  }
  if (m == 0) return;
  check(x && out, "x and out must be set");

  const std::string type = type_string(dt);
  auto pipeline = [&](const std::string &name) {
    Pipeline p = ctx.pipeline("experts.metal", name);
    if (p.simd_width != kSimdSize)
      throw std::runtime_error("quantized_matmul: " + name + " runs with SIMD width " + std::to_string(p.simd_width) +
                               ", the MLX kernels need " + std::to_string(kSimdSize));
    return p;
  };
  const int N = w.rows, K = w.cols, M = m;
  const DeviceInfo &info = ctx.info();
  // The crossover is MLX's for affine weights (qmv_batch_limit); UNMEASURED for MXFP4.
  const bool tiled = M >= qmv_batch_limit(K, N, info.architecture_generation, info.architecture_tier);
  s.set_pipeline(pipeline(tiled ? "mxfp4_qmm_t_" + type + "_alN_" + (N % 32 == 0 ? "1" : "0") : "mxfp4_qmv_" + type));
  s.set_buffer(w.weight, 0);
  s.set_buffer(w.scales, 1);
  s.set_buffer(x, 3);
  s.set_buffer(out, 4);
  s.set_bytes(&K, sizeof K, 5);
  s.set_bytes(&N, sizeof N, 6);
  if (tiled) {
    s.set_bytes(&M, sizeof M, 7);
    s.dispatch_threadgroups({size_t(ceildiv(N, 32)), size_t(ceildiv(M, 32)), 1}, {32, 2, 2});
  } else {
    s.dispatch_threadgroups({size_t(M), size_t(ceildiv(N, 8)), 1}, {32, 2, 1});
  }
  if (!w.bias) return;
  s.barrier();
  const uint32_t params[2] = {uint32_t(N), bias_kind};
  const Pipeline p = pipeline("mxfp4_add_bias_" + type);
  s.set_pipeline(p);
  s.set_buffer(out, 0);
  s.set_buffer(w.bias, 1);
  s.set_bytes(params, sizeof params, 2);
  s.dispatch_threads({size_t(N), size_t(M), 1}, {std::min(p.max_threads, size_t(N)), 1, 1});
}

}  // namespace

void quantized_matmul(MetalContext &ctx, Stream &s, DType dt, Buffer x, int m, const QuantMatrix &w, Buffer out) {
  if (w.mode == QuantMode::kMxfp4) return mxfp4_matmul(ctx, s, dt, x, m, w, out);
  check(dt == DType::kF16 || dt == DType::kBF16, "activation type must be kF16 or kBF16");
  // The MLX kernels read scales and biases as the activation type (affine_qmv_fast and the others take
  // `const device T* scales`).
  check(w.scale_dtype == dt, "scale_dtype must equal the activation type");
  check(w.bits == 4 || w.bits == 8, "bits must be 4 or 8, got " + std::to_string(w.bits));
  check(w.group_size == 32 || w.group_size == 64 || w.group_size == 128,
        "group_size must be 32, 64 or 128, got " + std::to_string(w.group_size));
  check(w.rows > 0 && w.cols > 0, "rows and cols must be positive, got " + std::to_string(w.rows) + " x " +
                                      std::to_string(w.cols));
  check(w.cols % w.group_size == 0,
        "cols " + std::to_string(w.cols) + " is not a multiple of group_size " + std::to_string(w.group_size));
  check(m >= 0, "m must not be negative, got " + std::to_string(m));
  check(w.weight && w.scales && w.biases, "weight, scales and biases must all be set");
  const std::string bias_name = w.bias ? "add_bias_" + type_string(dt) + "_" + bias_tag(w.bias_dtype) : "";
  if (m == 0) return;
  check(x && out, "x and out must be set");

  const DeviceInfo &info = ctx.info();
  const int gen = info.architecture_generation;
  const char tier = info.architecture_tier;
  const int M = m, N = w.rows, K = w.cols;
  const Call c{ctx, s, dt, x, w, out, M, N, K,
               "_" + type_string(dt) + "_gs_" + std::to_string(w.group_size) + "_b_" + std::to_string(w.bits)};

  // quantized.cpp:2470, dispatch_qmm_t with non_batched = true. The qmm_int_nax and qmm_splitk_nax routes
  // need the neural accelerators and are not ported.
  if (M <= 16 && use_qmv_mma(x, w, dt, M, N, K, gen, tier))
    qmv_mma(c, gen);
  else if (M >= qmv_batch_limit(K, N, gen, tier))
    qmm_splitk(c);
  else
    dispatch_qmv(c, gen);
  if (w.bias) add_bias(c, ctx.pipeline(kShader, bias_name));
}

}  // namespace tnd::metal
