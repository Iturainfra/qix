// expert_ffn: router, top-k, the chosen experts' gate, up and down projections and their weighted sum,
// all encoded into the caller's stream. Nothing is read back: the GPU reads which expert a row uses.
//
// A slot is one (token, choice) pair. The three projections run over slot rows in one of two ways:
//  * per slot (few tokens): one matrix-vector product per slot, each reading its expert's weights.
//  * grouped (many tokens): the GPU sorts the slots by expert and cuts each expert's rows into tiles of
//    32, so one read of the weights serves 32 rows. One dispatch per projection covers every expert.
//    Its grid holds the most tiles the routing can produce, and an unused tile returns at once, so no
//    indirect dispatch is needed.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "csrc/metal/ops_experts.h"

namespace tnd::metal {
namespace {

constexpr const char *kShader = "experts.metal";

// The kernels hard-code 32-lane simdgroups and 32-row tiles.
constexpr size_t kSimdSize = 32;
constexpr int kTile = 32;

// Grouped from this many slots per expert on, n * per_token / experts; per slot below it. Measured on an
// M4 Max (applegpu_g16s), 2026-12-29, weak charger: 32 experts, hidden and intermediate 2880, 4 per
// token, bf16, uniform routing, lowest GPU time of 3 alternating passes. 4 slots per expert (n = 32):
// per slot 3.1 ms, grouped 4.0. 6 (n = 48): 4.5 against 4.1. 12 (n = 96): 8.9 against 4.4.
constexpr int kGroupedSlotsPerExpert = 6;

// Tokens one pass takes; a longer input runs in passes that reuse the scratch. It bounds the scratch:
// 3 * 2048 * per_token rows of hidden or intermediate size. UNMEASURED.
constexpr int kChunkTokens = 2048;

void check(bool ok, const std::string &what) {
  if (!ok) throw std::invalid_argument("expert_ffn: " + what);
}

// The shader's code for a bias: 0 = none.
uint32_t bias_kind(const Buffer &b, DType t) {
  if (!b) return 0;
  if (t == DType::kF16) return 1;
  if (t == DType::kBF16) return 2;
  check(t == DType::kF32, "bias dtype " + std::to_string(static_cast<int>(t)) + " is not a float type");
  return 3;
}

void check_experts(const ExpertMatrix &m, const char *name, int experts, int rows, int cols) {
  const std::string who = std::string(name) + " experts";
  check(m.experts == experts, who + ": " + std::to_string(m.experts) + " experts, the router has " +
                                  std::to_string(experts));
  check(m.all.rows == rows && m.all.cols == cols,
        who + ": [" + std::to_string(m.all.rows) + ", " + std::to_string(m.all.cols) + "], expected [" +
            std::to_string(rows) + ", " + std::to_string(cols) + "]");
  check(m.all.mode == QuantMode::kMxfp4,
        who + ": only MXFP4 experts are supported, affine experts are not");
  check(m.all.bits == 4 && m.all.group_size == 32, who + ": MXFP4 is 4 bits with group_size 32, got " +
                                                       std::to_string(m.all.bits) + " and " +
                                                       std::to_string(m.all.group_size));
  check(cols % 32 == 0, who + ": cols " + std::to_string(cols) + " is not a multiple of 32");  // so both sizes are
  check(m.all.weight && m.all.scales, who + ": weight and scales must be set");
  check(!m.all.biases, who + ": MXFP4 has no quantization biases");
  bias_kind(m.bias, m.bias_dtype);
}

void check_layer(const ExpertLayer &l, DType dt) {
  check(dt == DType::kF16 || dt == DType::kBF16, "activation type must be kF16 or kBF16");
  const int experts = l.router.rows, hidden = l.router.cols, inter = l.gate.all.rows;
  check(experts > 0 && hidden > 0 && inter > 0, "router [" + std::to_string(experts) + ", " + std::to_string(hidden) +
                                                    "], intermediate " + std::to_string(inter));
  check(l.per_token >= 1 && l.per_token <= experts,
        "per_token " + std::to_string(l.per_token) + " is not in 1 .. " + std::to_string(experts));
  check(l.swiglu_limit > 0, "swiglu_limit must be positive, got " + std::to_string(l.swiglu_limit));
  check_experts(l.gate, "gate", experts, inter, hidden);
  check_experts(l.up, "up", experts, inter, hidden);
  check_experts(l.down, "down", experts, hidden, inter);
  bias_kind(l.router.bias, l.router.bias_dtype);
}

// Where each part of the scratch starts, for one pass of `tokens` tokens.
struct Layout {
  size_t logits, chosen, weight, place, row_expert, order, count, tiles, io, gate, up, total = 0;
  int max_tiles;

  Layout(const ExpertLayer &l, int tokens, DType dt) {
    const size_t n = tokens, k = l.per_token, experts = l.router.rows, slots = n * k;
    const size_t hidden = l.router.cols, inter = l.gate.all.rows, size = dtype_size(dt);
    // Each expert gets at most ceil(n / 32) tiles, and all of them at most slots / 32 full ones and one
    // part-filled one each.
    max_tiles = static_cast<int>(std::min(experts * ((n + kTile - 1) / kTile), slots / kTile + experts));
    auto take = [this](size_t bytes) {
      const size_t at = total;
      total += (bytes + 255) / 256 * 256;
      return at;
    };
    logits = take(n * experts * size);
    chosen = take(slots * 4);
    weight = take(slots * 4);
    place = take(slots * 4);
    row_expert = take(slots * 4);
    order = take(slots * 4);
    count = take(experts * 4);
    tiles = take(size_t(max_tiles) * 12);
    // x in grouped order for gate and up, then the down projection's output: the second is written only
    // after the last read of the first.
    io = take(slots * hidden * size);
    gate = take(slots * inter * size);
    up = take(slots * inter * size);
  }
};

struct ExpertParams {
  int32_t K, N;
  uint32_t weight_words, scale_bytes, rows_per_input;
};

struct Pass {
  MetalContext &ctx;
  Stream &s;
  const ExpertLayer &l;
  std::string type;  // "float16_t" or "bfloat16_t"

  Pipeline pipeline(const std::string &name) const {
    Pipeline p = ctx.pipeline(kShader, name);
    if (p.simd_width != kSimdSize)
      throw std::runtime_error("expert_ffn: " + name + " runs with SIMD width " + std::to_string(p.simd_width) +
                               ", the kernels need " + std::to_string(kSimdSize));
    return p;
  }
  void threads(const Pipeline &p, size_t x, size_t y) const {
    s.dispatch_threads({x, y, 1}, {std::min(p.max_threads, x), 1, 1});
  }
  static ExpertParams params(const ExpertMatrix &m, int rows_per_input) {
    const uint32_t cells = static_cast<uint32_t>(m.all.rows) * static_cast<uint32_t>(m.all.cols);
    return {m.all.cols, m.all.rows, cells / 8, cells / 32, static_cast<uint32_t>(rows_per_input)};
  }
  // out[slot] = in[slot / rows_per_input] * W[expert[slot]]^T
  void per_slot(const ExpertMatrix &m, Buffer in, Buffer out, Buffer expert, int slots, int rows_per_input) const {
    const ExpertParams p = params(m, rows_per_input);
    s.set_pipeline(pipeline("moe_expert_qmv_" + type));
    s.set_buffer(m.all.weight, 0);
    s.set_buffer(m.all.scales, 1);
    s.set_buffer(in, 2);
    s.set_buffer(out, 3);
    s.set_buffer(expert, 4);
    s.set_bytes(&p, sizeof p, 5);
    s.dispatch_threadgroups({size_t(slots), size_t(m.all.rows + 7) / 8, 1}, {kSimdSize, 2, 1});
  }
  // The same over grouped rows: each tile's rows of `in` times that tile's expert.
  void grouped(const ExpertMatrix &m, Buffer in, Buffer out, Buffer tiles, int max_tiles) const {
    const ExpertParams p = params(m, 1);
    s.set_pipeline(pipeline("moe_expert_qmm_" + type));
    s.set_buffer(m.all.weight, 0);
    s.set_buffer(m.all.scales, 1);
    s.set_buffer(in, 2);
    s.set_buffer(out, 3);
    s.set_buffer(tiles, 4);
    s.set_bytes(&p, sizeof p, 5);
    s.dispatch_threadgroups({size_t(m.all.rows / kTile), size_t(max_tiles), 1}, {kSimdSize, 2, 2});
  }
};

void encode_pass(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, const ExpertLayer &l, Buffer scratch,
                 Buffer out) {
  const Layout at(l, n, dt);
  const Pass pass{ctx, s, l, dt == DType::kF16 ? "float16_t" : "bfloat16_t"};
  const int experts = l.router.rows, hidden = l.router.cols, inter = l.gate.all.rows, k = l.per_token;
  const int slots = n * k;
  const Buffer logits = scratch.at(at.logits), chosen = scratch.at(at.chosen), weight = scratch.at(at.weight),
               place = scratch.at(at.place), io = scratch.at(at.io), gate = scratch.at(at.gate),
               up = scratch.at(at.up);

  // The router's bias is added by the top-k kernel, in float.
  QuantMatrix router = l.router;
  router.bias = Buffer{};
  quantized_matmul(ctx, s, dt, x, n, router, logits);
  s.barrier();
  {
    const struct {
      uint32_t experts, per_token, bias_kind;
    } p{uint32_t(experts), uint32_t(k), bias_kind(l.router.bias, l.router.bias_dtype)};
    const Pipeline q = pass.pipeline("moe_topk_" + pass.type);
    s.set_pipeline(q);
    s.set_buffer(logits, 0);
    s.set_buffer(l.router.bias ? l.router.bias : logits, 1);  // unread without a bias, but must be bound
    s.set_buffer(chosen, 2);
    s.set_buffer(weight, 3);
    s.set_buffer(place, 4);
    s.set_bytes(&p, sizeof p, 5);
    pass.threads(q, size_t(n), 1);
  }
  s.barrier();

  const bool grouped = int64_t(slots) >= int64_t(kGroupedSlotsPerExpert) * experts;
  // The expert of each projection row: a row is a slot, or a place in the grouped order.
  const Buffer row_expert = grouped ? scratch.at(at.row_expert) : chosen;
  const Buffer tiles = scratch.at(at.tiles);
  if (grouped) {
    const Buffer order = scratch.at(at.order), count = scratch.at(at.count);
    const uint32_t total = uint32_t(slots);
    const Pipeline sort = pass.pipeline("moe_sort");
    s.set_pipeline(sort);
    s.set_buffer(chosen, 0);
    s.set_buffer(order, 1);
    s.set_buffer(place, 2);
    s.set_buffer(row_expert, 3);
    s.set_buffer(count, 4);
    s.set_bytes(&total, sizeof total, 5);
    pass.threads(sort, size_t(experts), 1);
    s.barrier();
    const struct {
      uint32_t experts, max_tiles;
    } plan_params{uint32_t(experts), uint32_t(at.max_tiles)};
    s.set_pipeline(pass.pipeline("moe_plan"));
    s.set_buffer(count, 0);
    s.set_buffer(tiles, 1);
    s.set_bytes(&plan_params, sizeof plan_params, 2);
    s.dispatch_threads({1}, {1});
    const uint32_t pack_params[2] = {uint32_t(hidden), uint32_t(k)};
    const Pipeline pack = pass.pipeline("moe_pack");
    s.set_pipeline(pack);
    s.set_buffer(x, 0);
    s.set_buffer(order, 1);
    s.set_buffer(io, 2);
    s.set_bytes(pack_params, sizeof pack_params, 3);
    pass.threads(pack, size_t(hidden), size_t(slots));
    s.barrier();
    pass.grouped(l.gate, io, gate, tiles, at.max_tiles);
    pass.grouped(l.up, io, up, tiles, at.max_tiles);
  } else {
    pass.per_slot(l.gate, x, gate, row_expert, slots, k);
    pass.per_slot(l.up, x, up, row_expert, slots, k);
  }
  s.barrier();
  {
    const struct {
      uint32_t cols, gate_kind, up_kind;
      float limit;
    } p{uint32_t(inter), bias_kind(l.gate.bias, l.gate.bias_dtype), bias_kind(l.up.bias, l.up.bias_dtype),
        l.swiglu_limit};
    const Pipeline q = pass.pipeline("moe_swiglu_" + pass.type);
    s.set_pipeline(q);
    s.set_buffer(gate, 0);
    s.set_buffer(up, 1);
    s.set_buffer(row_expert, 2);
    s.set_buffer(l.gate.bias ? l.gate.bias : up, 3);  // unread without a bias, but must be bound
    s.set_buffer(l.up.bias ? l.up.bias : up, 4);
    s.set_bytes(&p, sizeof p, 5);
    pass.threads(q, size_t(inter), size_t(slots));
  }
  s.barrier();
  if (grouped)
    pass.grouped(l.down, gate, io, tiles, at.max_tiles);
  else
    pass.per_slot(l.down, gate, io, row_expert, slots, 1);
  s.barrier();
  const struct {
    uint32_t cols, per_token, bias_kind;
  } p{uint32_t(hidden), uint32_t(k), bias_kind(l.down.bias, l.down.bias_dtype)};
  const Pipeline q = pass.pipeline("moe_combine_" + pass.type);
  s.set_pipeline(q);
  s.set_buffer(io, 0);
  s.set_buffer(row_expert, 1);
  s.set_buffer(place, 2);
  s.set_buffer(weight, 3);
  s.set_buffer(l.down.bias ? l.down.bias : weight, 4);
  s.set_buffer(out, 5);
  s.set_bytes(&p, sizeof p, 6);
  pass.threads(q, size_t(hidden), size_t(n));
}

}  // namespace

size_t expert_scratch_bytes(const ExpertLayer &l, int max_tokens, DType dt) {
  check_layer(l, dt);
  check(max_tokens >= 0, "max_tokens must not be negative, got " + std::to_string(max_tokens));
  return Layout(l, std::clamp(max_tokens, 1, kChunkTokens), dt).total;
}

void expert_ffn(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, const ExpertLayer &l, Buffer scratch,
                Buffer out) {
  check_layer(l, dt);
  check(n >= 0, "n must not be negative, got " + std::to_string(n));
  if (n == 0) return;
  check(x && scratch && out, "x, scratch and out must be set");
  const size_t row = size_t(l.router.cols) * dtype_size(dt);
  for (int first = 0; first < n; first += kChunkTokens) {
    if (first > 0) s.barrier();  // the passes share the scratch
    encode_pass(ctx, s, dt, x.at(first * row), std::min(kChunkTokens, n - first), l, scratch, out.at(first * row));
  }
}

}  // namespace tnd::metal
