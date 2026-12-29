// The MXFP4 matmul and expert_ffn against golden values from mlx 0.33.0 and mlx-lm 0.32.2. Each input
// is built from the integer hash `bits`, so the run that made the goldens had the same bytes.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "csrc/metal/ops_experts.h"

using namespace tnd::metal;

namespace {

constexpr auto kMxfp4 = decltype(QuantMatrix::mode)::kMxfp4;

uint32_t bits(uint32_t seed, size_t i) {
  uint32_t z = static_cast<uint32_t>(i) * 0x9E3779B1u + seed * 0x85EBCA6Bu;
  z ^= z >> 16;
  z *= 0x7FEB352Du;
  z ^= z >> 15;
  z *= 0x846CA68Bu;
  z ^= z >> 16;
  return z;
}

// The values here are multiples of 1/64 up to 2, exact in both 16-bit types.
uint16_t encode(DType t, float v) {
  if (t == DType::kF16) {
    const __fp16 h = v;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
  }
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>(u >> 16);
}
float decode(DType t, uint16_t u) {
  if (t == DType::kF16) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return h;
  }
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

Buffer words(MetalContext &ctx, uint32_t seed, size_t n) {
  std::vector<uint32_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = bits(seed, i);
  return upload(ctx, v);
}
// MXFP4 scale bytes for 2^-4 .. 2^-2: the byte b stands for 2^(b - 127).
Buffer scale_bytes(MetalContext &ctx, uint32_t seed, size_t n) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(123 + bits(seed, i) % 3);
  return upload(ctx, v);
}
std::vector<float> random_floats(uint32_t seed, size_t n) {  // k / 64 in [-1, 1]
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(static_cast<int>(bits(seed, i) % 129) - 64) / 64.0f;
  return v;
}
Buffer tensor(MetalContext &ctx, DType t, const std::vector<float> &v) {
  std::vector<uint16_t> u(v.size());
  for (size_t i = 0; i < v.size(); ++i) u[i] = encode(t, v[i]);
  return upload(ctx, u);
}
std::vector<float> read(MetalContext &ctx, DType t, Buffer b, size_t n) {
  const auto *u = static_cast<const uint16_t *>(ctx.contents(b));
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = decode(t, u[i]);
  return v;
}

// ||got - want|| / ||want||
double relative_error(const std::vector<float> &got, const float *want) {
  double diff = 0, norm = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    diff += std::pow(double(got[i]) - want[i], 2);
    norm += std::pow(double(want[i]), 2);
  }
  return std::sqrt(diff / norm);
}

// The given rows of y [n, cols], then, when `sums`, the column sums over all n rows.
std::vector<float> pick(const std::vector<float> &y, int cols, const std::vector<int> &rows, bool sums) {
  std::vector<float> out;
  for (int r : rows) out.insert(out.end(), y.begin() + size_t(r) * cols, y.begin() + size_t(r + 1) * cols);
  if (sums) {
    std::vector<double> total(cols, 0.0);
    for (size_t i = 0; i < y.size(); ++i) total[i % cols] += y[i];
    out.insert(out.end(), total.begin(), total.end());
  }
  return out;
}

// The golden layer: 8 experts, 3 per token, hidden 64, intermediate 96, limit 2 so that both clamps act.
// The router's weight is the first 8 rows of the identity, so logit e = x[e] + e / 64.
constexpr int kExperts = 8, kPerToken = 3, kHidden = 64, kInter = 96, kRows = 300;

struct Layer {
  ExpertLayer l;
  Buffer scales[3];
};

Layer make_layer(MetalContext &ctx, DType t) {
  Layer m;
  ExpertMatrix *parts[3] = {&m.l.gate, &m.l.up, &m.l.down};
  for (int i = 0; i < 3; ++i) {
    ExpertMatrix &p = *parts[i];
    const int rows = i == 2 ? kHidden : kInter, cols = i == 2 ? kInter : kHidden;
    const size_t cells = size_t(kExperts) * rows * cols;
    p.experts = kExperts;
    p.all.rows = rows;
    p.all.cols = cols;
    p.all.bits = 4;
    p.all.group_size = 32;
    p.all.mode = kMxfp4;
    p.all.weight = words(ctx, 10 + i, cells / 8);
    m.scales[i] = p.all.scales = scale_bytes(ctx, 20 + i, cells / 32);
    p.bias = tensor(ctx, t, random_floats(30 + i, size_t(kExperts) * rows));
    p.bias_dtype = t;
  }
  std::vector<uint32_t> identity(kExperts * kHidden / 4, 0);
  std::vector<float> bias(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    identity[size_t(e) * kHidden / 4 + e / 4] = 64u << (8 * (e % 4));
    bias[e] = static_cast<float>(e) / 64.0f;
  }
  QuantMatrix &r = m.l.router;
  r.rows = kExperts;
  r.cols = kHidden;
  r.bits = 8;
  r.group_size = 64;
  r.scale_dtype = t;
  r.weight = upload(ctx, identity);
  r.scales = tensor(ctx, t, std::vector<float>(kExperts, 1.0f / 64.0f));
  r.biases = tensor(ctx, t, std::vector<float>(kExperts, 0.0f));
  r.bias = tensor(ctx, t, bias);
  r.bias_dtype = t;
  m.l.per_token = kPerToken;
  m.l.swiglu_limit = 2.0f;
  return m;
}

// The first 8 features of a row are a permutation of -1, -0.75 .. 0.75, so no two logits tie. It is the
// stable argsort of 8 hashes: feature e takes the index of the e-th smallest.
std::vector<float> layer_input() {
  std::vector<float> x = random_floats(40, size_t(kRows) * kHidden);
  for (int t = 0; t < kRows; ++t) {
    std::vector<std::pair<uint32_t, int>> order(kExperts);
    for (int e = 0; e < kExperts; ++e) order[e] = {bits(41, size_t(t) * kExperts + e), e};
    std::sort(order.begin(), order.end());
    for (int e = 0; e < kExperts; ++e) x[size_t(t) * kHidden + e] = static_cast<float>(order[e].second) * 0.25f - 1.0f;
  }
  return x;
}

std::vector<float> run(MetalContext &ctx, DType t, const ExpertLayer &l, const std::vector<float> &x, int n) {
  Buffer in = tensor(ctx, t, x), out = ctx.allocate(size_t(n) * kHidden * 2);
  Buffer scratch = ctx.allocate(expert_scratch_bytes(l, n, t));
  auto s = ctx.new_stream();
  expert_ffn(ctx, *s, t, in, n, l, scratch, out);
  std::string err;
  EXPECT_TRUE(s->wait(&err)) << err;
  return read(ctx, t, out, size_t(n) * kHidden);
}

// Golden values: the first row, the last row and the column sums for the matmul; rows 0 .. 4, rows 150
// and 299 and the column sums over 300 rows for the layer.
const float kMatmul3[120] = {
    -0.539062, 0.75, 6.1875, 0.414062, 3.6875, 1.57812, 4.875, 4.0625, -4.1875, 3.125,
    6.6875, 1.875, 5.53125, 3.67188, -0.460938, 0.386719, -2.23438, 5.5625, 3.20312, -2.625,
    6.125, -5.5625, 0.148438, -0.90625, 8.125, -3.10938, -4, 1.74219, -0.335938, 0.441406,
    -3, -5.46875, 0.195312, 0.796875, 0.515625, 1.07812, 6.34375, -6.875, 1.0625, -2.40625,
    -0.742188, -3.57812, -6.8125, -0.554688, 1.33594, 0.765625, 4.4375, -0.445312, 1.02344, -6.09375,
    0.5625, -4.625, 1.14062, -1, 0.234375, -11.125, -4.03125, -2.32812, -1.57812, -3.90625,
    3.17188, 0.46875, 0.367188, -4.375, -3.45312, -3.39062, 1.29688, 0.507812, -2.78125, -2.625,
    2.92188, 2.14062, -0.851562, -1.98438, -3.76562, -2.51562, -1.96875, -0.0390625, 2.21875, 2.39062,
    1.0625, -2.0625, -1.03906, 1.52344, 3.84375, 6.40625, 7.5, 3.67188, -8.22656, -2.96484,
    5.75, -1.34375, 12.9531, 0.21875, 3.92969, -15.0508, -8.48438, 3.60547, 1.875, -8.28906,
    13.8594, -8.85938, -0.28125, -2.6875, 7.0625, -7.09375, -2.8125, 2.14453, 0.664062, -0.964844,
    4.17188, -8.57812, 3.14062, -0.953125, 2.5, -1.98438, 7.10938, -7.82812, 2.40234, -1.51562,
};
const float kMatmul40[120] = {
    -0.539062, 0.75, 6.1875, 0.414062, 3.6875, 1.57812, 4.875, 4.0625, -4.1875, 3.125,
    6.6875, 1.875, 5.53125, 3.67188, -0.460938, 0.386719, -2.23438, 5.5625, 3.20312, -2.625,
    6.125, -5.5625, 0.148438, -0.90625, 8.125, -3.10938, -4, 1.74219, -0.335938, 0.441406,
    -3, -5.46875, 0.195312, 0.796875, 0.515625, 1.07812, 6.34375, -6.875, 1.0625, -2.40625,
    3.57812, 1.54688, 2.26562, -1.16406, -3.70312, -1.32812, 3.39062, 0.199219, -2.51562, 3.10938,
    -1.10938, 8.8125, 5.4375, 0.820312, 5.625, -6.3125, -0.863281, 5.5, 4.84375, -2.21875,
    1.25, -2.8125, 1.33594, 1.39844, -1.04688, -0.855469, -0.789062, -2.45312, -3.96875, -1.32031,
    5.5625, 0.0888672, 5.0625, 2.0625, 0.0078125, 1.40625, 3.125, 1.75, -6.625, -1.46875,
    24.6445, -22.1719, -17.1992, 9.59863, 20.2773, 62.9336, 26.8789, 20.0527, -47.2148, -48.6211,
    68.9414, 48.3594, 56.4141, 16.4395, 23.9375, -26.3398, -48.584, 63.6816, 22.8867, -35.9258,
    40.1543, -32.7539, 15.3271, 18.082, 19.5283, -29.9961, -34.9395, 13.4531, -20.2695, -5.45508,
    -13.0215, -19.2666, 55.4258, -2.64453, 36.623, 8.1875, 9.58594, -14.9785, -29.9609, -35.9434,
};
const float kLayerHead[320] = {
    -8.5625, 4.65625, 0.0546875, 4.1875, -1.92188, -2.71875, 6.375, -1.76562, 0.367188, 0.804688,
    -1.71875, -4.34375, -6.40625, 2.9375, 3.09375, 3.35938, -0.359375, 5.5, 1.375, 4,
    1.90625, -0.126953, 8.125, 6.125, 5.5, -1.05469, 3.375, -16.625, 4.59375, 0.015625,
    0.804688, 2.15625, 0.550781, 3.125, 2, 5.1875, 0.34375, -4.53125, 2.01562, -1.57031,
    5, -1.25781, -3.09375, -1.46875, 4.21875, -0.886719, -0.78125, -1.75, -1.70312, 4.65625,
    -4.0625, -3.98438, -4.71875, -2.875, 4.4375, -1.89844, -7.125, -3.53125, -9.0625, -0.71875,
    -8.9375, 3.20312, 1.75, -3.6875, 0.9375, -0.484375, 8.375, -3.67188, 0.238281, -19,
    1.75, 0.178711, -5.375, -2.8125, 7.375, -3.21875, 4.0625, 9.625, 1.71094, 1.69531,
    4.65625, 2.8125, -0.40625, 1.78906, 0.5625, -3.4375, 0.554688, -4, -4.28125, 5.5625,
    -9.4375, -5.875, -2.5625, 3.71875, -1.70312, -5.1875, -4.75, 7.8125, 5.1875, 3.09375,
    5, -11.125, 6.5, 2.84375, -3.85938, -0.9375, -3.65625, 0.21875, 2.09375, 1.34375,
    -0.453125, 1.95312, -3.8125, -3.17188, 0.09375, -0.710938, -3.84375, -4.75, 7.875, 5.125,
    1.20312, 6.5625, -0.921875, -3.92188, -0.0996094, 4.65625, -0.300781, -2.32812, -5.625, 1.875,
    -3.28125, -0.296875, 5.125, -6.1875, 3.78125, -4.40625, -1.14062, -1.23438, -4.125, 4.46875,
    -0.601562, 1.3125, 1.64844, 0.707031, -5.9375, 13.4375, 0.765625, 0.214844, -0.632812, -5.625,
    2.78125, 1, 11.3125, 1.0625, -2.73438, -9.5, -3.57812, 1.50781, 3.73438, -3.53125,
    1.0625, -4.4375, -6.03125, 1.07812, 0.125, 4.53125, -1.01562, -1.5, 12.5, -1.04688,
    -2.20312, 6.75, -3.59375, -2.57812, -11.125, 4.3125, -1.70312, 1.53906, -0.84375, 1.32812,
    -2.64062, 2.32812, 2.07812, 1.05469, -3.375, -3.625, 1.66406, -0.179688, -0.710938, -1.25,
    -7.75, -0.0234375, -5.34375, 3.1875, -8.3125, -2.84375, 3.0625, 0.109375, -2.75, 5.75,
    3.8125, -0.3125, -3.8125, 2.28125, 3.3125, 7.125, -8.25, -1.89062, -2.40625, -5.15625,
    2.25, -2.59375, 6.1875, 5.59375, 5.84375, -4.5625, -0.00830078, 3.85938, 1.78906, 5.875,
    3.65625, -0.207031, 5, 0.3125, 0.207031, 3.9375, 9.5, 6.1875, -2.20312, 7.5625,
    13.25, -1.44531, 1.90625, 4.3125, 1.96875, -2.15625, 2.45312, 0.6875, -0.179688, -1.0625,
    -1.17969, -4.125, 4.875, 0.46875, -4.21875, 1.71875, 7.3125, 2.46875, 5.03125, 8.9375,
    -0.601562, -4.46875, -0.441406, 1.90625, 1.46094, -6.75, -3.34375, 3.40625, -1.15625, -1.09375,
    0.609375, -2.5, -4.625, -1.75781, 2.8125, 2.54688, -5.125, -0.640625, 4.15625, -1.96875,
    0.253906, -1.15625, -5.34375, 9.125, -5.5625, -0.921875, -1.40625, -1.27344, 1.34375, -3.04688,
    9, 1.10938, -9.875, 1.05469, 11.1875, -2.10938, -0.0664062, 0.34375, 11.5, -4.78125,
    8.625, -5.6875, -8.375, 1.95312, 2.23438, -0.65625, -1.74219, 4.28125, -6.46875, -1.80469,
    -7.125, 2.28125, -1.35938, -5.46875, -3.89062, 10.6875, 5.0625, -1, -6.46875, -1.00781,
    6.90625, 1.97656, 3.98438, 4.4375, 2.26562, -2.48438, 0.498047, -1.80469, -2.60938, 0.34375,
};
const float kLayerRows[128] = {
    -2.875, -4, -5.59375, 0.412109, -7.9375, 1.78125, 3.21875, -1.69531, -2.5, -0.21875,
    2.0625, -5, 1.39844, -8.25, 2.78125, -3.48438, 7.8125, -1.85156, -1.42969, -1.13281,
    3.73438, -0.6875, 2.875, -2.07812, -2.51562, -0.5, 5.0625, -1.48438, -5.375, -0.375,
    -3.92188, -0.867188, -0.40625, 3.25, 2.51562, 2.71875, 2.95312, -4.53125, 6, -0.5625,
    0.40625, 0.953125, -0.171875, -7.375, -2.98438, 1.59375, 2.28125, 4.375, -3.78125, 4.375,
    0.929688, 8, 5.4375, 1.64062, -5.53125, 6.1875, 0.90625, -6.75, -6.25, -3.03125,
    -9.125, -1.5, -4.5625, 0.980469, -4.59375, 1.59375, 3.65625, 3.73438, -4.875, 3.92188,
    -5.8125, 5.84375, -2.40625, 0.484375, -5.9375, -7.9375, 7.1875, 1.63281, 4.21875, -0.703125,
    3.6875, 6.40625, -0.134766, 0.164062, 2.65625, -9.8125, 5.1875, -9.8125, -0.34375, 7.6875,
    -4.09375, -3.20312, -1.9375, -1.32812, -2.8125, 2, -0.6875, 9.25, 13.25, 4.5,
    -10.3125, -3.125, 0.5625, 0.1875, 6.3125, 0.408203, 1.75, -1.64844, -11.375, 0.949219,
    1.78125, 0.828125, -2.96875, 5.25, 3.625, 2.03125, -6.8125, -1.71875, 6.34375, 2.9375,
    -4.125, -2.98438, -0.71875, -1.72656, -4.1875, 8.375, -0.1875, -5.25,
};
const float kLayerSum[64] = {
    -704.485, 334.538, -79.0098, 11.9141, -268.57, -350.07, -221.843, 121.909, 60.3457, 118.138,
    22.6943, 227.173, 684.189, 277.618, -72.3916, 179.51, -153.106, 748.398, 79.9531, 97.624,
    -224.324, -26.5449, -77.7081, 277.902, 678.222, -292.644, 63.8809, -706.12, 231.431, -229.859,
    147.937, -187.064, 245.271, -348.445, 248.214, -151.891, -22.9746, -18.8687, 770.191, 4.9082,
    411.096, 356.232, -308.563, -680.275, 496.639, -148.84, -258.202, 59.584, -103.134, -129.476,
    372.151, 596.868, 60.8374, -294.127, 265.283, 510.969, -104.194, 540.307, -619.748, -45.2568,
    -616.109, 235.142, -365.767, -170.74,
};

}  // namespace

TEST(MetalExperts, Mxfp4MatmulMatchesMlx) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const int rows = 40, cols = 96;
  // m = 3 runs the matrix-vector kernel, m = 40 the tiled one, whose last tile of rows is part empty.
  for (int m : {3, 40}) {
    QuantMatrix w;
    w.rows = rows;
    w.cols = cols;
    w.bits = 4;
    w.group_size = 32;
    w.mode = kMxfp4;
    w.weight = words(*ctx, 1, rows * cols / 8);
    w.scales = scale_bytes(*ctx, 2, rows * cols / 32);
    w.bias = tensor(*ctx, DType::kBF16, random_floats(3, rows));
    std::vector<float> x = random_floats(4, size_t(40) * cols);
    x.resize(size_t(m) * cols);
    Buffer in = tensor(*ctx, DType::kBF16, x), out = ctx->allocate(size_t(m) * rows * 2);
    auto s = ctx->new_stream();
    quantized_matmul(*ctx, *s, DType::kBF16, in, m, w, out);
    ASSERT_TRUE(s->wait(&err)) << err;
    const auto y = read(*ctx, DType::kBF16, out, size_t(m) * rows);
    const double e = relative_error(pick(y, rows, {0, m - 1}, true), m == 3 ? kMatmul3 : kMatmul40);
    std::printf("mxfp4 matmul m %d: relative error %.2e\n", m, e);
    EXPECT_LT(e, 5e-3) << "m " << m;
  }
}

TEST(MetalExperts, LayerMatchesMlxLmMlpBlock) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const Layer layer = make_layer(*ctx, DType::kBF16);
  const std::vector<float> x = layer_input();
  // n = 1 and 5 multiply per slot, n = 300 groups the slots by expert.
  for (int n : {1, 5, kRows}) {
    const auto y = run(*ctx, DType::kBF16, layer.l, std::vector<float>(x.begin(), x.begin() + size_t(n) * kHidden), n);
    double e;
    if (n < kRows) {
      std::vector<int> rows(n);
      for (int r = 0; r < n; ++r) rows[r] = r;
      e = relative_error(pick(y, kHidden, rows, false), kLayerHead);
    } else {
      e = std::max(relative_error(pick(y, kHidden, {0, 1, 2, 3, 4}, false), kLayerHead),
                   std::max(relative_error(pick(y, kHidden, {150, 299}, false), kLayerRows),
                            relative_error(pick(y, kHidden, {}, true), kLayerSum)));
    }
    std::printf("expert_ffn n %d: relative error %.2e\n", n, e);
    EXPECT_LT(e, 1e-2) << "n " << n;
  }
  // Longer than one pass: the same 300 rows over and over give the same rows of output.
  const int n = 2100;
  std::vector<float> longer(size_t(n) * kHidden);
  for (size_t i = 0; i < longer.size(); ++i) longer[i] = x[i % x.size()];
  const auto y = run(*ctx, DType::kBF16, layer.l, longer, n);
  const auto base = run(*ctx, DType::kBF16, layer.l, x, kRows);
  for (size_t i = 0; i < y.size(); ++i) ASSERT_NEAR(y[i], base[i % base.size()], 0.05f) << "element " << i;
}

// Router weight 0 and router bias 0 but for expert 0: every token sees the same logits, seven of them
// tied, so each takes experts 1, 2 and 3 and no token chooses 0 or 4 .. 7. Their scales are then made
// NaN: a kernel that still read one of them would put NaN in the output.
TEST(MetalExperts, UnchosenExpertsAreNeverReadAndTiesTakeTheLowerExpert) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const DType t = DType::kF16;
  Layer layer = make_layer(*ctx, t);
  std::vector<float> bias(kExperts, 0.0f);
  bias[0] = -100.0f;
  layer.l.router.bias = tensor(*ctx, t, bias);
  std::memset(ctx->contents(layer.l.router.weight), 0, size_t(kExperts) * kHidden);
  for (int n : {2, 100}) {  // per slot, grouped
    std::vector<float> x = random_floats(50, size_t(n) * kHidden);
    const auto clean = run(*ctx, t, layer.l, x, n);
    Layer poisoned = layer;
    ExpertMatrix *parts[3] = {&poisoned.l.gate, &poisoned.l.up, &poisoned.l.down};
    for (ExpertMatrix *p : parts) {
      const size_t bytes = size_t(p->all.rows) * p->all.cols / 32;
      std::vector<uint8_t> scales(kExperts * bytes);
      std::memcpy(scales.data(), ctx->contents(p->all.scales), scales.size());
      for (int e : {0, 4, 5, 6, 7}) std::memset(scales.data() + e * bytes, 0xFF, bytes);
      p->all.scales = upload(*ctx, scales);
    }
    const auto got = run(*ctx, t, poisoned.l, x, n);
    for (size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], clean[i]) << "n " << n << " element " << i;
    // The check can fail: expert 1 is chosen, so poisoning it too changes the output. (down, because a
    // NaN in the gate can be lost in the gate's min().)
    const size_t bytes = size_t(kHidden) * kInter / 32;
    std::memset(static_cast<uint8_t *>(ctx->contents(poisoned.l.down.all.scales)) + bytes, 0xFF, bytes);
    const auto hit = run(*ctx, t, poisoned.l, x, n);
    EXPECT_NE(std::memcmp(hit.data(), clean.data(), hit.size() * sizeof(float)), 0) << "n " << n;
  }
  ExpertLayer affine = layer.l;
  affine.up.all.mode = decltype(QuantMatrix::mode)::kAffine;
  EXPECT_THROW(expert_scratch_bytes(affine, 1, t), std::invalid_argument);
}
