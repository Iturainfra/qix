// The Gated DeltaNet mixer (ops_gated_delta.h). One step, for x [tokens, hidden]:
//   qkv, z, a, b = the four input projections
//   q, k, v      = silu(causal depthwise conv(window ++ qkv)); q and k L2-normalised per head
//   y            = per value head, over the row's tokens in order, with state S [key_dim, value_dim]:
//                    S = g * S;  S += k (beta * (v - k^T S));  y = q^T S
//   out          = out_proj(rms_norm(y) * weight * silu(z))
//
// State of one request in one layer (gated_delta_state_bytes bytes, what a checkpoint saves):
//   byte 0              conv window [conv_kernel - 1, conv_dim] in the activation type, the last inputs of the
//                       convolution (qkv before the conv), oldest row first; then zeros up to 16 bytes
//   byte matrix_offset  float [value_heads, key_dim, value_dim], value_dim contiguous
// The state is float. A bf16 state would halve the matrices and round them once per step; the Hopper engine does
// that (tnd/models/qwen3_x_moe.py, LinearStateStore). Not built here.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "csrc/metal/ops_gated_delta.h"

namespace tnd::metal {
namespace {

constexpr const char *kShader = "gated_delta.metal";
// The l2norm eps of the reference (mlx_lm gated_delta.normalize_qk). It is not the layer's rms_norm eps.
constexpr float kQkNormEps = 1e-6f;
// Each scratch region starts on this boundary; quantized_matmul's vector loads need 16 bytes.
constexpr size_t kRegionAlign = 256;
constexpr size_t kStateAlign = 16;
constexpr size_t kSimd = 32;
// The recurrence kernel holds at most 8 float4 of keys per lane (shaders/gated_delta.metal, `state[8]`).
constexpr int kMaxVecs = 8;

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void check(bool ok, const std::string &what) {
  if (!ok) throw std::invalid_argument("gated_delta: " + what);
}

const char *activation_name(DType dt) {
  check(dt == DType::kF16 || dt == DType::kBF16, "activation type must be kF16 or kBF16");
  return dt == DType::kF16 ? "f16" : "bf16";
}

const char *float_name(const char *what, DType dt) {
  if (dt == DType::kF16) return "f16";
  if (dt == DType::kBF16) return "bf16";
  check(dt == DType::kF32, std::string(what) + " dtype " + std::to_string(static_cast<int>(dt)) + " is not a float type");
  return "f32";
}

// The sizes of one layer, checked.
struct Shape {
  size_t conv_dim, value_total, hidden;
  int lanes, vecs;  // lanes of a SIMD-group per value column, float4 of keys per lane
};

Shape shape_of(const GatedDeltaLayer &l) {
  check(l.key_heads > 0 && l.value_heads > 0 && l.key_dim > 0 && l.value_dim > 0 && l.conv_kernel > 0,
        "key_heads " + std::to_string(l.key_heads) + ", value_heads " + std::to_string(l.value_heads) + ", key_dim " +
            std::to_string(l.key_dim) + ", value_dim " + std::to_string(l.value_dim) + " and conv_kernel " +
            std::to_string(l.conv_kernel) + " must be positive");
  check(l.value_heads % l.key_heads == 0, "value_heads " + std::to_string(l.value_heads) +
                                              " is not a multiple of key_heads " + std::to_string(l.key_heads));
  // Every lane of a column takes the same number of keys, a multiple of 4, at most 4 * kMaxVecs.
  int lanes = 1;
  while (lanes < static_cast<int>(kSimd) && l.key_dim > lanes * 4 * kMaxVecs) lanes *= 2;
  check(l.key_dim % (lanes * 4) == 0 && l.key_dim / (lanes * 4) <= kMaxVecs,
        "key_dim " + std::to_string(l.key_dim) + " does not split over " + std::to_string(lanes) +
            " lanes of a multiple of 4 keys");
  const int columns = static_cast<int>(kSimd) / lanes;
  check(l.value_dim % 4 == 0 && l.value_dim % columns == 0,
        "value_dim " + std::to_string(l.value_dim) + " is not a multiple of 4 and of " + std::to_string(columns));
  Shape s;
  s.lanes = lanes;
  s.vecs = l.key_dim / (lanes * 4);
  s.value_total = static_cast<size_t>(l.value_heads) * l.value_dim;
  s.conv_dim = 2 * static_cast<size_t>(l.key_heads) * l.key_dim + s.value_total;
  s.hidden = static_cast<size_t>(l.out.rows > 0 ? l.out.rows : 0);
  return s;
}

size_t matrix_offset(const GatedDeltaLayer &l, const Shape &sh, DType dt) {
  return align_up(static_cast<size_t>(l.conv_kernel - 1) * sh.conv_dim * dtype_size(dt), kStateAlign);
}

// Where each scratch region starts, for `tokens` tokens.
struct Scratch {
  size_t projected, conv, z, a, b, gates, y, bytes;
};

Scratch scratch_layout(const GatedDeltaLayer &l, const Shape &sh, size_t tokens, DType dt) {
  const size_t e = dtype_size(dt), heads = l.value_heads;
  Scratch s{};
  size_t at = 0;
  auto region = [&](size_t per_token) {
    const size_t start = at;
    at += align_up(tokens * per_token, kRegionAlign);
    return start;
  };
  s.projected = region(sh.conv_dim * e);
  s.conv = region(sh.conv_dim * e);
  s.z = region(sh.value_total * e);
  s.a = region(heads * e);
  s.b = region(heads * e);
  s.gates = region(heads * 2 * sizeof(float));
  s.y = region(sh.value_total * e);
  s.bytes = at;
  return s;
}

// GdnParams in the shader.
struct Params {
  uint32_t tokens, rows, conv_dim, kernel_width;
  uint32_t key_heads, value_heads, key_dim, value_dim;
  uint64_t state_bytes, matrix_offset;
  float qk_eps;
  uint32_t pad = 0;
};
static_assert(sizeof(Params) == 56);

Pipeline pipeline32(MetalContext &ctx, const std::string &name, const std::vector<FunctionConstant> &constants = {}) {
  Pipeline p = ctx.pipeline(kShader, name, constants);
  if (p.simd_width != kSimd) throw std::runtime_error("gated_delta: " + name + " needs 32-lane simdgroups");
  return p;
}

// Threads of a threadgroup that reduces over `elements` at 4 (or 1) a thread: whole SIMD-groups.
size_t group_threads(const Pipeline &p, size_t elements) {
  return std::min(align_up(elements, kSimd), p.max_threads / kSimd * kSimd);
}

size_t partial_bytes(size_t threads) { return align_up(threads / kSimd * sizeof(float), 16); }

void check_projection(const QuantMatrix &w, const char *name, size_t rows, size_t cols) {
  check(w.rows >= 0 && static_cast<size_t>(w.rows) == rows && w.cols >= 0 && static_cast<size_t>(w.cols) == cols,
        std::string(name) + " is [" + std::to_string(w.rows) + ", " + std::to_string(w.cols) + "], expected [" +
            std::to_string(rows) + ", " + std::to_string(cols) + "]");
}

}  // namespace

size_t gated_delta_state_bytes(const GatedDeltaLayer &l, DType dt) {
  activation_name(dt);
  const Shape sh = shape_of(l);
  return matrix_offset(l, sh, dt) + static_cast<size_t>(l.value_heads) * l.key_dim * l.value_dim * sizeof(float);
}

size_t gated_delta_scratch_bytes(const GatedDeltaLayer &l, int max_tokens, DType dt) {
  activation_name(dt);
  check(max_tokens >= 0, "max_tokens " + std::to_string(max_tokens) + " is negative");
  return scratch_layout(l, shape_of(l), max_tokens, dt).bytes;
}

void gated_delta(MetalContext &ctx, Stream &s, DType dt, Buffer x, const RecurrentBatch &b, const GatedDeltaLayer &l,
                 Buffer states, Buffer scratch, Buffer out) {
  const std::string t = activation_name(dt);
  const Shape sh = shape_of(l);
  check(l.out.rows > 0 && l.in_qkv.cols == l.out.rows, "the hidden size of in_qkv and out differ");
  check_projection(l.in_qkv, "in_qkv", sh.conv_dim, sh.hidden);
  check_projection(l.in_z, "in_z", sh.value_total, sh.hidden);
  check_projection(l.in_a, "in_a", l.value_heads, sh.hidden);
  check_projection(l.in_b, "in_b", l.value_heads, sh.hidden);
  check_projection(l.out, "out", sh.hidden, sh.value_total);
  check(l.eps >= 0, "eps " + std::to_string(l.eps) + " is negative");
  const std::string conv_type = float_name("conv_weight", l.conv_dtype);
  const std::string a_type = float_name("a_log", l.a_log_dtype);
  const std::string bias_type = float_name("dt_bias", l.dt_bias_dtype);
  const std::string norm_type = float_name("norm_weight", l.norm_dtype);
  check(b.rows >= 0 && b.tokens >= 0,
        "rows " + std::to_string(b.rows) + " and tokens " + std::to_string(b.tokens) + " must not be negative");
  if (b.rows == 0 || b.tokens == 0) return;
  check(x && out && scratch && states, "x, out, scratch and states must be set");
  check(b.query_start && b.slots && b.fresh, "query_start, slots and fresh must be set");
  check(l.conv_weight && l.a_log && l.dt_bias && l.norm_weight, "the layer's weights must be set");

  const size_t tokens = b.tokens, rows = b.rows, heads = l.value_heads;
  const Scratch at = scratch_layout(l, sh, tokens, dt);
  const Buffer projected = scratch.at(at.projected), conv = scratch.at(at.conv), z = scratch.at(at.z),
               a = scratch.at(at.a), bb = scratch.at(at.b), gates = scratch.at(at.gates), y = scratch.at(at.y);
  const Params params{static_cast<uint32_t>(tokens),
                      static_cast<uint32_t>(rows),
                      static_cast<uint32_t>(sh.conv_dim),
                      static_cast<uint32_t>(l.conv_kernel),
                      static_cast<uint32_t>(l.key_heads),
                      static_cast<uint32_t>(l.value_heads),
                      static_cast<uint32_t>(l.key_dim),
                      static_cast<uint32_t>(l.value_dim),
                      gated_delta_state_bytes(l, dt),
                      matrix_offset(l, sh, dt),
                      kQkNormEps};

  quantized_matmul(ctx, s, dt, x, b.tokens, l.in_qkv, projected);
  quantized_matmul(ctx, s, dt, x, b.tokens, l.in_z, z);
  quantized_matmul(ctx, s, dt, x, b.tokens, l.in_a, a);
  quantized_matmul(ctx, s, dt, x, b.tokens, l.in_b, bb);
  s.barrier();

  // Convolution of q and k (with their norm), of v, and the gates: three independent dispatches.
  auto bind_conv = [&](const Pipeline &p) {
    s.set_pipeline(p);
    s.set_buffer(projected, 0);
    s.set_buffer(l.conv_weight, 1);
    s.set_buffer(conv, 2);
    s.set_bytes(&params, sizeof params, 3);
    s.set_buffer(b.query_start, 4);
    s.set_buffer(b.slots, 5);
    s.set_buffer(b.fresh, 6);
    s.set_buffer(states, 7);
  };
  {
    const Pipeline p = pipeline32(ctx, "gdn_conv_qk_" + t + "_" + conv_type);
    const size_t threads = group_threads(p, (l.key_dim + 3) / 4);
    bind_conv(p);
    s.set_threadgroup_memory(partial_bytes(threads), 0);
    s.dispatch_threadgroups({2 * static_cast<size_t>(l.key_heads), tokens}, {threads});
  }
  {
    const Pipeline p = pipeline32(ctx, "gdn_conv_v_" + t + "_" + conv_type);
    bind_conv(p);
    s.dispatch_threads({sh.value_total, tokens}, {std::min(p.max_threads, sh.value_total)});
  }
  {
    const Pipeline p = pipeline32(ctx, "gdn_gates_" + t + "_" + a_type + "_" + bias_type);
    s.set_pipeline(p);
    s.set_buffer(a, 0);
    s.set_buffer(bb, 1);
    s.set_buffer(l.a_log, 2);
    s.set_buffer(l.dt_bias, 3);
    s.set_buffer(gates, 4);
    s.set_bytes(&params, sizeof params, 5);
    s.dispatch_threads({heads, tokens}, {std::min(p.max_threads, heads)});
  }
  s.barrier();

  // The window (after the convolutions read it) and the recurrent matrices are different bytes of the state.
  if (l.conv_kernel > 1) {
    const Pipeline p = pipeline32(ctx, "gdn_window");
    s.set_pipeline(p);
    s.set_buffer(projected, 0);
    s.set_buffer(states, 1);
    s.set_bytes(&params, sizeof params, 2);
    s.set_buffer(b.query_start, 3);
    s.set_buffer(b.slots, 4);
    s.set_buffer(b.fresh, 5);
    s.dispatch_threads({sh.conv_dim, rows}, {std::min(p.max_threads, sh.conv_dim)});
  }
  {
    const Pipeline p = pipeline32(ctx, "gdn_recurrence_" + t,
                                  {FunctionConstant::Int(0, sh.lanes), FunctionConstant::Int(1, sh.vecs)});
    const size_t simdgroups = static_cast<size_t>(l.value_dim) / (kSimd / sh.lanes);
    const size_t per_group = std::min(simdgroups, p.max_threads / kSimd);
    s.set_pipeline(p);
    s.set_buffer(conv, 0);
    s.set_buffer(gates, 1);
    s.set_buffer(y, 2);
    s.set_bytes(&params, sizeof params, 3);
    s.set_buffer(b.query_start, 4);
    s.set_buffer(b.slots, 5);
    s.set_buffer(b.fresh, 6);
    s.set_buffer(states, 7);
    s.dispatch_threadgroups({(simdgroups + per_group - 1) / per_group, heads, rows}, {per_group * kSimd});
  }
  s.barrier();

  {
    const Pipeline p = pipeline32(ctx, "gdn_gated_norm_" + t + "_" + norm_type);
    const size_t threads = group_threads(p, l.value_dim / 4);
    const struct {
      uint32_t dim;
      float eps;
    } norm{static_cast<uint32_t>(l.value_dim), l.eps};
    s.set_pipeline(p);
    s.set_buffer(y, 0);
    s.set_buffer(z, 1);
    s.set_buffer(l.norm_weight, 2);
    s.set_bytes(&norm, sizeof norm, 3);
    s.set_threadgroup_memory(partial_bytes(threads), 0);
    s.dispatch_threadgroups({heads, tokens}, {threads});
  }
  s.barrier();

  quantized_matmul(ctx, s, dt, y, b.tokens, l.out, out);
}

}  // namespace tnd::metal
