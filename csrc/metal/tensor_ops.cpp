// Embedding lookup, RMS norm, elementwise ops and row gather. Each function encodes one dispatch.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "csrc/metal/ops.h"

namespace tnd::metal {
namespace {

constexpr const char *kFile = "tensor_ops.metal";
constexpr size_t kMaxElements = size_t{1} << 31;

const char *activation_name(const char *op, DType dt) {
  if (dt == DType::kF16) return "f16";
  if (dt == DType::kBF16) return "bf16";
  throw std::invalid_argument(std::string(op) + ": activation dtype " + std::to_string(static_cast<int>(dt)) +
                              " is not f16 or bf16");
}

const char *float_name(const char *op, const char *what, DType dt) {
  if (dt == DType::kF16) return "f16";
  if (dt == DType::kBF16) return "bf16";
  if (dt == DType::kF32) return "f32";
  throw std::invalid_argument(std::string(op) + ": " + what + " dtype " + std::to_string(static_cast<int>(dt)) +
                              " is not a float type");
}

void elementwise(const char *op, MetalContext &ctx, Stream &s, DType dt, Buffer a, Buffer b, size_t count,
                 Buffer out) {
  const std::string fn = std::string(op) + "_" + activation_name(op, dt);
  if (count > kMaxElements)
    throw std::invalid_argument(std::string(op) + ": count " + std::to_string(count) + " is over 2^31");
  if (count == 0) return;
  const Pipeline p = ctx.pipeline(kFile, fn);
  s.set_pipeline(p);
  s.set_buffer(a, 0);
  s.set_buffer(b, 1);
  s.set_buffer(out, 2);
  s.dispatch_threads({count}, {std::min(p.max_threads, count)});
}

}  // namespace

void quantized_embedding(MetalContext &ctx, Stream &s, DType dt, Buffer ids, int n, const QuantMatrix &w,
                         Buffer out) {
  const std::string fn = std::string("embed_") + activation_name("quantized_embedding", dt) + "_" +
                         float_name("quantized_embedding", "scale", w.scale_dtype);
  if (w.mode != QuantMode::kAffine || w.bias)
    throw std::invalid_argument("quantized_embedding: only an affine matrix (mode kAffine) without an additive bias");
  if (w.bits != 4 && w.bits != 8)
    throw std::invalid_argument("quantized_embedding: bits " + std::to_string(w.bits) + " is not 4 or 8");
  if (w.group_size != 32 && w.group_size != 64 && w.group_size != 128)
    throw std::invalid_argument("quantized_embedding: group_size " + std::to_string(w.group_size) +
                                " is not 32, 64 or 128");
  if (w.rows <= 0 || w.cols <= 0 || w.cols % w.group_size != 0)
    throw std::invalid_argument("quantized_embedding: shape [" + std::to_string(w.rows) + ", " +
                                std::to_string(w.cols) + "] does not fit group_size " +
                                std::to_string(w.group_size));
  if (n < 0) throw std::invalid_argument("quantized_embedding: n " + std::to_string(n) + " is negative");
  if (n == 0) return;
  const uint32_t params[4] = {static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols),
                              static_cast<uint32_t>(w.bits), static_cast<uint32_t>(w.group_size)};
  const Pipeline p = ctx.pipeline(kFile, fn);
  s.set_pipeline(p);
  s.set_buffer(ids, 0);
  s.set_buffer(w.weight, 1);
  s.set_buffer(w.scales, 2);
  s.set_buffer(w.biases, 3);
  s.set_buffer(out, 4);
  s.set_bytes(params, sizeof params, 5);
  s.dispatch_threads({static_cast<size_t>(w.cols), static_cast<size_t>(n)},
                     {std::min(p.max_threads, static_cast<size_t>(w.cols))});
}

namespace {

void norm_rows(MetalContext &ctx, Stream &s, DType dt, Buffer x, Buffer delta, int n, int dim, Buffer weight,
               DType weight_dtype, float eps, Buffer out) {
  const std::string op = delta ? "add_rms_norm" : "rms_norm";
  const std::string fn = op + "_" + activation_name(op.c_str(), dt) + "_" + float_name(op.c_str(), "weight", weight_dtype);
  if (n < 0 || dim <= 0 || dim % 4 != 0)
    throw std::invalid_argument(op + ": shape [" + std::to_string(n) + ", " + std::to_string(dim) + "]");
  if (n == 0) return;
  const Pipeline p = ctx.pipeline(kFile, fn);
  if (p.simd_width != 32) throw std::runtime_error(op + ": needs 32-lane simdgroups");
  // Whole SIMD-groups, no more than the row can use at 4 elements a thread.
  const size_t simd = p.simd_width;
  const size_t wanted = (static_cast<size_t>(dim) / 4 + simd - 1) / simd * simd;
  const size_t threads = std::min(wanted, p.max_threads / simd * simd);
  const struct {
    uint32_t dim;
    float eps;
  } params{static_cast<uint32_t>(dim), eps};
  s.set_pipeline(p);
  s.set_buffer(x, 0);
  s.set_buffer(weight, 1);
  s.set_buffer(out, 2);
  s.set_bytes(&params, sizeof params, 3);
  if (delta) s.set_buffer(delta, 4);
  s.set_threadgroup_memory((threads / simd * sizeof(float) + 15) / 16 * 16, 0);
  s.dispatch_threadgroups({static_cast<size_t>(n)}, {threads});
}

}  // namespace

void rms_norm(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int dim, Buffer weight, DType weight_dtype,
              float eps, Buffer out) {
  norm_rows(ctx, s, dt, x, Buffer{}, n, dim, weight, weight_dtype, eps, out);
}

void add_rms_norm(MetalContext &ctx, Stream &s, DType dt, Buffer h, Buffer delta, int n, int dim, Buffer weight,
                  DType weight_dtype, float eps, Buffer out) {
  if (!delta) throw std::invalid_argument("add_rms_norm: delta is empty");
  norm_rows(ctx, s, dt, h, delta, n, dim, weight, weight_dtype, eps, out);
}

void add(MetalContext &ctx, Stream &s, DType dt, Buffer a, Buffer b, size_t count, Buffer out) {
  elementwise("add", ctx, s, dt, a, b, count, out);
}

void silu_mul(MetalContext &ctx, Stream &s, DType dt, Buffer gate, Buffer up, size_t count, Buffer out) {
  elementwise("silu_mul", ctx, s, dt, gate, up, count, out);
}

void sigmoid_gate(MetalContext &ctx, Stream &s, DType dt, Buffer x, Buffer gate, size_t count, Buffer out) {
  elementwise("sigmoid_gate", ctx, s, dt, x, gate, count, out);
}

void gather_rows(MetalContext &ctx, Stream &s, DType dt, Buffer x, int dim, Buffer rows, int n, Buffer out) {
  activation_name("gather_rows", dt);
  if (n < 0 || dim <= 0)
    throw std::invalid_argument("gather_rows: shape [" + std::to_string(n) + ", " + std::to_string(dim) + "]");
  if (n == 0) return;
  const uint32_t d = static_cast<uint32_t>(dim);
  const Pipeline p = ctx.pipeline(kFile, "gather_rows_u16");
  s.set_pipeline(p);
  s.set_buffer(x, 0);
  s.set_buffer(rows, 1);
  s.set_buffer(out, 2);
  s.set_bytes(&d, sizeof d, 3);
  s.dispatch_threads({static_cast<size_t>(dim), static_cast<size_t>(n)},
                     {std::min(p.max_threads, static_cast<size_t>(dim))});
}

}  // namespace tnd::metal
