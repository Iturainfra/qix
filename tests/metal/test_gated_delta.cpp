#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "csrc/metal/ops_gated_delta.h"

using namespace tnd::metal;

// kGolden below is mlx-lm 0.32.2's GatedDeltaNet (mlx 0.33.0) on the layer and input make_layer() and
// input() build, output element [t, (7 t + 32 j) % 128] for t < 32, j < 4. This script printed it:
//
// import mlx.core as mx, mlx.nn as nn, numpy as np
// from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
// def mix(seed, n):
//     x = np.uint32(seed * 0x9E3779B9 & 0xFFFFFFFF) + np.arange(n, dtype=np.uint32)
//     x ^= x >> 16; x *= np.uint32(0x7FEB352D); x ^= x >> 15; x *= np.uint32(0x846CA68B); x ^= x >> 16
//     return x
// def grid(seed, shape, div):  # (k - 128) / div, exact in bf16
//     v = (mix(seed, int(np.prod(shape))) % 257).astype(np.float32) - 128
//     return mx.array((v / div).reshape(shape))
// def bf(a): return a.astype(mx.bfloat16)
// hidden, hk, dk, hv, dv = 128, 2, 64, 6, 32
// net = GatedDeltaNet(TextModelArgs(hidden_size=hidden, linear_num_value_heads=hv, linear_num_key_heads=hk,
//     linear_key_head_dim=dk, linear_value_head_dim=dv, linear_conv_kernel_dim=4))
// def quant(seed, cols, rows):
//     q = nn.QuantizedLinear(cols, rows, bias=False, group_size=64, bits=4)
//     scales = ((mix(seed + 1, rows * cols // 64) % 32 + 1).astype(np.float32) / 1024).reshape(rows, cols // 64)
//     q.weight = mx.array(mix(seed, rows * cols // 8).reshape(rows, cols // 8))
//     q.scales = bf(mx.array(scales)); q.biases = bf(mx.array(-8 * scales))
//     return q
// c = 2 * hk * dk + hv * dv
// net.in_proj_qkv = quant(1, hidden, c); net.in_proj_z = quant(3, hidden, hv * dv)
// net.in_proj_a = quant(5, hidden, hv); net.in_proj_b = quant(7, hidden, hv)
// net.out_proj = quant(9, hv * dv, hidden)
// net.conv1d.weight = bf(grid(11, (c, 4, 1), 128))
// net.A_log = grid(12, (hv,), 64); net.dt_bias = bf(grid(13, (hv,), 64))
// net.norm.weight = bf(mx.array(((mix(14, dv) % 129).astype(np.float32) / 128 + 0.5)))
// net.eval()
// out = np.array(net(bf(grid(15, (32, hidden), 128))[None]).astype(mx.float32))[0]
// want = [out[t, (7 * t + 32 * j) % hidden] for t in range(32) for j in range(4)]
// print(", ".join("%.6gf" % v for v in want))
// print("rms", float(np.sqrt((out ** 2).mean())), "max", float(np.abs(out).max()))

namespace {

constexpr int kHidden = 128, kTokens = 32;
// Measured on an M4 Max against mlx-lm: 0.012 at most on kGolden's elements, 0.019 over the whole [32, 128] output
// (rms 0.32). Against mlx-lm run in float32 the output is 0.015 off at most, and mlx-lm's own bf16 run 0.019: the
// difference is bf16 rounding.
constexpr float kGoldenTolerance = 0.025f;
// Splitting the prompt gave identical bits on an M4 Max. A step of another size may run other quantized_matmul
// kernels, which can round a bf16 value differently, so one bf16 step at 1 is allowed.
constexpr float kSplitTolerance = 1.0f / 128;

const float kGolden[] = {
    -0.0422363f, 0.0131836f, -0.0145264f, 0.00382996f, -0.15918f, -0.152344f, -0.0927734f, -0.245117f, -0.435547f,
    0.574219f, 0.150391f, -0.197266f, 0.251953f, 0.0307617f, 0.15918f, -0.792969f, 0.125f, -0.0849609f, 0.0288086f,
    0.0223389f, -0.0217285f, -0.0854492f, -0.574219f, -0.107422f, 0.433594f, 0.123535f, -0.0737305f, -0.322266f,
    -0.00714111f, -0.0127563f, -0.257812f, -0.0942383f, -0.243164f, -0.414062f, 0.212891f, -0.198242f, 0.515625f,
    -0.355469f, -0.09375f, -0.213867f, -0.100586f, -0.316406f, 0.527344f, -0.75f, 0.0529785f, -0.0913086f, -0.158203f,
    0.0146484f, -0.209961f, 0.257812f, -0.198242f, 0.198242f, -0.382812f, 0.0415039f, 0.196289f, 0.339844f,
    -0.371094f, -0.345703f, -0.695312f, -0.0192871f, -0.636719f, -0.632812f, 0.168945f, -0.178711f, 0.511719f,
    -0.460938f, 0.09375f, -0.0429688f, 0.136719f, -0.0498047f, -0.00454712f, -0.273438f, -0.151367f, 0.132812f,
    0.261719f, -0.527344f, -0.0830078f, 1.04688f, -0.574219f, 0.386719f, 0.0834961f, -0.15332f, -0.0996094f,
    -0.00154114f, -1.25781f, 0.165039f, -0.115234f, 0.130859f, -0.25f, 0.0737305f, 0.0522461f, -0.102051f,
    -0.0375977f, -0.162109f, 0.106445f, 0.119141f, 0.0368652f, 0.0668945f, -0.722656f, 0.328125f, 0.168945f,
    0.117676f, -0.249023f, -0.0888672f, -0.0578613f, 0.0986328f, 0.103027f, 0.170898f, 0.0239258f, 0.065918f,
    -0.0257568f, 0.182617f, 0.847656f, -0.8125f, -0.0169678f, -0.298828f, 0.386719f, 0.332031f, 0.367188f, 0.349609f,
    0.0424805f, 0.398438f, -0.0593262f, 0.582031f, -0.197266f, 0.287109f, 0.178711f, 0.185547f,
};

uint32_t mix(uint32_t seed, uint32_t i) {
  uint32_t x = seed * 0x9E3779B9u + i;
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  return x ^ (x >> 16);
}

uint16_t to_bf16(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t u) {
  const uint32_t b = uint32_t{u} << 16;
  float v;
  std::memcpy(&v, &b, 4);
  return v;
}

template <typename T>
Buffer upload(MetalContext &ctx, const std::vector<T> &v) {
  Buffer b = ctx.allocate(v.size() * sizeof(T));
  std::memcpy(ctx.contents(b), v.data(), v.size() * sizeof(T));
  return b;
}

// (k - 128) / div with k < 257: exact in bf16.
std::vector<uint16_t> grid(uint32_t seed, size_t n, float div) {
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = to_bf16((static_cast<float>(mix(seed, i) % 257) - 128) / div);
  return v;
}

QuantMatrix quant(MetalContext &ctx, uint32_t seed, int rows, int cols) {
  std::vector<uint32_t> weight(static_cast<size_t>(rows) * cols / 8);
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = mix(seed, i);
  std::vector<uint16_t> scales(static_cast<size_t>(rows) * cols / 64), biases(scales.size());
  for (size_t i = 0; i < scales.size(); ++i) {
    const float scale = static_cast<float>(mix(seed + 1, i) % 32 + 1) / 1024;
    scales[i] = to_bf16(scale);
    biases[i] = to_bf16(-8 * scale);
  }
  return {upload(ctx, weight), upload(ctx, scales), upload(ctx, biases), rows, cols, 4, 64, DType::kBF16};
}

GatedDeltaLayer make_layer(MetalContext &ctx) {
  GatedDeltaLayer l;
  l.key_heads = 2, l.key_dim = 64, l.value_heads = 6, l.value_dim = 32, l.conv_kernel = 4, l.eps = 1e-6f;
  const int values = l.value_heads * l.value_dim, conv_dim = 2 * l.key_heads * l.key_dim + values;
  l.in_qkv = quant(ctx, 1, conv_dim, kHidden);
  l.in_z = quant(ctx, 3, values, kHidden);
  l.in_a = quant(ctx, 5, l.value_heads, kHidden);
  l.in_b = quant(ctx, 7, l.value_heads, kHidden);
  l.out = quant(ctx, 9, kHidden, values);
  l.conv_weight = upload(ctx, grid(11, static_cast<size_t>(conv_dim) * l.conv_kernel, 128));
  std::vector<float> a_log(l.value_heads), norm(l.value_dim);
  for (int i = 0; i < l.value_heads; ++i) a_log[i] = (static_cast<float>(mix(12, i) % 257) - 128) / 64;
  l.a_log = upload(ctx, a_log);
  l.a_log_dtype = DType::kF32;
  l.dt_bias = upload(ctx, grid(13, l.value_heads, 64));
  std::vector<uint16_t> weight(l.value_dim);
  for (int i = 0; i < l.value_dim; ++i) weight[i] = to_bf16(static_cast<float>(mix(14, i) % 129) / 128 + 0.5f);
  l.norm_weight = upload(ctx, weight);
  return l;
}

std::vector<uint16_t> input(uint32_t seed) { return grid(seed, static_cast<size_t>(kTokens) * kHidden, 128); }

// Request states in one buffer, filled with a value a fresh row must not read.
struct States {
  Buffer base;
  size_t slot_bytes;
  uint8_t *slot(MetalContext &ctx, int i) const { return static_cast<uint8_t *>(ctx.contents(base)) + i * slot_bytes; }
};
States make_states(MetalContext &ctx, const GatedDeltaLayer &l, int slots) {
  States s{Buffer{}, gated_delta_state_bytes(l, DType::kBF16)};
  s.base = ctx.allocate(slots * s.slot_bytes);
  std::memset(ctx.contents(s.base), 0x3f, slots * s.slot_bytes);
  return s;
}

struct Row {
  std::vector<uint16_t> x;  // [tokens, hidden]
  int slot, fresh;
};

// One gated_delta step over `rows`; returns out [tokens, hidden].
std::vector<float> step(MetalContext &ctx, const GatedDeltaLayer &l, const States &states, const std::vector<Row> &rows) {
  std::vector<uint16_t> x;
  std::vector<int32_t> start{0}, slots, fresh;
  for (const Row &r : rows) {
    x.insert(x.end(), r.x.begin(), r.x.end());
    start.push_back(static_cast<int32_t>(x.size() / kHidden));
    slots.push_back(r.slot);
    fresh.push_back(r.fresh);
  }
  const RecurrentBatch b{upload(ctx, start), upload(ctx, slots), upload(ctx, fresh), static_cast<int>(rows.size()),
                         start.back()};
  Buffer out = ctx.allocate(x.size() * 2);
  Buffer scratch = ctx.allocate(gated_delta_scratch_bytes(l, b.tokens, DType::kBF16));
  auto s = ctx.new_stream();
  gated_delta(ctx, *s, DType::kBF16, upload(ctx, x), b, l, states.base, scratch, out);
  std::string err;
  EXPECT_TRUE(s->wait(&err)) << err;
  std::vector<float> got(x.size());
  const auto *o = static_cast<const uint16_t *>(ctx.contents(out));
  for (size_t i = 0; i < got.size(); ++i) got[i] = from_bf16(o[i]);
  return got;
}

std::vector<uint16_t> slice(const std::vector<uint16_t> &x, int from, int to) {
  return {x.begin() + static_cast<size_t>(from) * kHidden, x.begin() + static_cast<size_t>(to) * kHidden};
}

// got == want[from, from + got.size()) within `tolerance`.
void expect_near(const std::vector<float> &got, const std::vector<float> &want, size_t from, float tolerance,
                 const char *what) {
  ASSERT_LE(from + got.size(), want.size()) << what;
  float worst = 0;
  for (size_t i = 0; i < got.size(); ++i) worst = std::fmax(worst, std::fabs(got[i] - want[from + i]));
  EXPECT_LE(worst, tolerance) << what;
}

// The window is bf16 and the matrices float.
void expect_same_state(MetalContext &ctx, const GatedDeltaLayer &l, const States &a, int i, const States &b, int j,
                       float tolerance, const char *what) {
  const size_t matrices = static_cast<size_t>(l.value_heads) * l.key_dim * l.value_dim;
  const size_t window_bytes = a.slot_bytes - matrices * sizeof(float);
  const auto *wa = reinterpret_cast<const uint16_t *>(a.slot(ctx, i));
  const auto *wb = reinterpret_cast<const uint16_t *>(b.slot(ctx, j));
  const size_t window = static_cast<size_t>(l.conv_kernel - 1) * l.in_qkv.rows;
  float worst = 0;
  for (size_t k = 0; k < window; ++k) worst = std::fmax(worst, std::fabs(from_bf16(wa[k]) - from_bf16(wb[k])));
  const auto *ma = reinterpret_cast<const float *>(a.slot(ctx, i) + window_bytes);
  const auto *mb = reinterpret_cast<const float *>(b.slot(ctx, j) + window_bytes);
  for (size_t k = 0; k < matrices; ++k) worst = std::fmax(worst, std::fabs(ma[k] - mb[k]));
  EXPECT_LE(worst, tolerance) << what;
}

}  // namespace

TEST(MetalGatedDelta, TheLayerMatchesMlxLm) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const GatedDeltaLayer l = make_layer(*ctx);
  const States states = make_states(*ctx, l, 1);
  const auto out = step(*ctx, l, states, {{input(15), 0, 1}});
  float worst = 0;
  for (int t = 0; t < kTokens; ++t)
    for (int j = 0; j < 4; ++j)
      worst = std::fmax(worst, std::fabs(out[t * kHidden + (7 * t + 32 * j) % kHidden] - kGolden[t * 4 + j]));
  EXPECT_LE(worst, kGoldenTolerance);
}

TEST(MetalGatedDelta, OneStepTwoStepsAndTokenByTokenAgree) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const GatedDeltaLayer l = make_layer(*ctx);
  const States states = make_states(*ctx, l, 3);
  const auto x = input(15);
  const auto whole = step(*ctx, l, states, {{x, 0, 1}});

  expect_near(step(*ctx, l, states, {{slice(x, 0, 20), 1, 1}}), whole, 0, kSplitTolerance, "first 20 tokens");
  expect_near(step(*ctx, l, states, {{slice(x, 20, 32), 1, 0}}), whole, 20 * kHidden, kSplitTolerance, "last 12 tokens");
  expect_same_state(*ctx, l, states, 1, states, 0, kSplitTolerance, "state after 20 + 12");

  for (int t = 0; t < kTokens; ++t)
    expect_near(step(*ctx, l, states, {{slice(x, t, t + 1), 2, t == 0}}), whole, t * kHidden, kSplitTolerance,
                "token by token");
  expect_same_state(*ctx, l, states, 2, states, 0, kSplitTolerance, "state after token by token");
}

TEST(MetalGatedDelta, RowsOfOneBatchKeepTheirOwnState) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const GatedDeltaLayer l = make_layer(*ctx);
  const auto a = input(15), b = input(16);

  // Alone: A continues after 20 tokens, B starts.
  const States alone = make_states(*ctx, l, 3);
  step(*ctx, l, alone, {{slice(a, 0, 20), 2, 1}});
  const auto want_a = step(*ctx, l, alone, {{slice(a, 20, 32), 2, 0}});
  const auto want_b = step(*ctx, l, alone, {{slice(b, 0, 5), 0, 1}});

  // In one batch: B fresh in slot 0, a row with no tokens in slot 1, A in slot 2, and B again with no slot.
  const States states = make_states(*ctx, l, 3);
  step(*ctx, l, states, {{slice(a, 0, 20), 2, 1}});
  const std::vector<uint8_t> idle(states.slot(*ctx, 1), states.slot(*ctx, 1) + states.slot_bytes);
  const auto out = step(*ctx, l, states,
                        {{slice(b, 0, 5), 0, 1}, {{}, 1, 0}, {slice(a, 20, 32), 2, 0}, {slice(b, 0, 5), -1, 0}});
  ASSERT_EQ(out.size(), static_cast<size_t>(5 + 12 + 5) * kHidden);
  expect_near({out.begin(), out.begin() + 5 * kHidden}, want_b, 0, kSplitTolerance, "fresh row");
  expect_near({out.begin() + 5 * kHidden, out.begin() + 17 * kHidden}, want_a, 0, kSplitTolerance, "continued row");
  expect_near({out.begin() + 17 * kHidden, out.end()}, want_b, 0, kSplitTolerance, "row without a slot");
  expect_same_state(*ctx, l, states, 0, alone, 0, kSplitTolerance, "state of the fresh row");
  expect_same_state(*ctx, l, states, 2, alone, 2, kSplitTolerance, "state of the continued row");
  EXPECT_EQ(std::memcmp(states.slot(*ctx, 1), idle.data(), states.slot_bytes), 0) << "the idle slot changed";
}
