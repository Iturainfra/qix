#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

// The device's two 16-bit float types, written and read on the CPU.
uint16_t encode(DType t, float v) {
  uint16_t u;
  if (t == DType::kF16) {
    const __fp16 h = v;
    std::memcpy(&u, &h, 2);
  } else {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    u = static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  }
  return u;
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

std::vector<uint16_t> random_values(DType t, size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-6.0f, 6.0f);
  std::vector<uint16_t> out(n);
  for (auto &v : out) v = encode(t, d(rng));
  return out;
}

// Within a few units of the 16-bit type's precision.
void expect_close(DType t, uint16_t got, float want, size_t i) {
  const float rel = t == DType::kF16 ? 2e-3f : 1.6e-2f;
  ASSERT_NEAR(decode(t, got), want, rel * std::fabs(want) + 1e-3f) << "element " << i;
}

}  // namespace

TEST(MetalTensorOps, NormAddAndSiluMatchAFloatReference) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const float eps = 1e-6f;
  for (DType t : {DType::kF16, DType::kBF16}) {
    for (int dim : {128, 4096}) {
      const int n = 5;
      const size_t count = static_cast<size_t>(n) * dim;
      const auto a = random_values(t, count, 1), b = random_values(t, count, 2), w = random_values(t, dim, 3);
      Buffer ab = upload(*ctx, a), bb = upload(*ctx, b), wb = upload(*ctx, w);
      Buffer norm = ctx->allocate(count * 2), sum = upload(*ctx, a), silu = upload(*ctx, a), gated = upload(*ctx, a);
      auto s = ctx->new_stream();
      rms_norm(*ctx, *s, t, ab, n, dim, wb, t, eps, norm);
      add(*ctx, *s, t, sum, bb, count, sum);          // in place
      silu_mul(*ctx, *s, t, silu, bb, count, silu);   // in place
      sigmoid_gate(*ctx, *s, t, gated, bb, count, gated);  // in place
      ASSERT_TRUE(s->wait(&err)) << err;
      const auto *rn = static_cast<const uint16_t *>(ctx->contents(norm));
      const auto *ra = static_cast<const uint16_t *>(ctx->contents(sum));
      const auto *rs = static_cast<const uint16_t *>(ctx->contents(silu));
      const auto *rg = static_cast<const uint16_t *>(ctx->contents(gated));
      for (int r = 0; r < n; ++r) {
        double sq = 0;
        for (int j = 0; j < dim; ++j) sq += std::pow(decode(t, a[r * dim + j]), 2);
        const float scale = static_cast<float>(1.0 / std::sqrt(sq / dim + eps));
        for (int j = 0; j < dim; ++j) {
          const size_t i = static_cast<size_t>(r) * dim + j;
          const float x = decode(t, a[i]), y = decode(t, b[i]);
          expect_close(t, rn[i], x * scale * decode(t, w[j]), i);
          expect_close(t, ra[i], x + y, i);
          expect_close(t, rs[i], x / (1.0f + std::exp(-x)) * y, i);
          expect_close(t, rg[i], x / (1.0f + std::exp(-y)), i);
        }
      }
    }
  }
  auto s = ctx->new_stream();
  Buffer one = ctx->allocate(64);
  EXPECT_THROW(add(*ctx, *s, DType::kF32, one, one, 1, one), std::invalid_argument);
}

TEST(MetalTensorOps, EmbeddingAndGatherReadTheRightRows) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const int rows = 9, cols = 256, group = 64;
  std::mt19937 rng(7);
  for (DType t : {DType::kF16, DType::kBF16}) {
    for (int bits : {4, 8}) {
      std::vector<uint32_t> weight(rows * cols * bits / 32);
      for (auto &v : weight) v = rng();
      auto scales = random_values(t, rows * cols / group, 4);
      const auto biases = random_values(t, rows * cols / group, 5);
      QuantMatrix q{upload(*ctx, weight), upload(*ctx, scales), upload(*ctx, biases), rows, cols, bits, group, t};
      const std::vector<int32_t> ids{8, 0, 3, 3}, picks{2, 0};
      const int n = static_cast<int>(ids.size());
      Buffer out = ctx->allocate(n * cols * 2), got = ctx->allocate(picks.size() * cols * 2);
      auto s = ctx->new_stream();
      quantized_embedding(*ctx, *s, t, upload(*ctx, ids), n, q, out);
      s->barrier();
      gather_rows(*ctx, *s, t, out, cols, upload(*ctx, picks), static_cast<int>(picks.size()), got);
      ASSERT_TRUE(s->wait(&err)) << err;
      const auto *o = static_cast<const uint16_t *>(ctx->contents(out));
      const auto *bytes = reinterpret_cast<const uint8_t *>(weight.data());
      for (int r = 0; r < n; ++r) {
        for (int j = 0; j < cols; ++j) {
          const size_t k = static_cast<size_t>(ids[r]) * cols + j;
          const unsigned v = bits == 8 ? bytes[k] : (bytes[k / 2] >> (4 * (k % 2))) & 0xf;
          const size_t g = static_cast<size_t>(ids[r]) * (cols / group) + j / group;
          expect_close(t, o[r * cols + j], decode(t, scales[g]) * v + decode(t, biases[g]), r * cols + j);
        }
      }
      const auto *picked = static_cast<const uint16_t *>(ctx->contents(got));
      for (size_t r = 0; r < picks.size(); ++r)
        EXPECT_EQ(std::memcmp(picked + r * cols, o + picks[r] * cols, cols * 2), 0);
    }
  }
}

// The fused kernels round once where the separate ones round after every op, so they agree to a few units.
TEST(MetalTensorOps, FusedKernelsMatchTheirSeparateForms) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const int n = 6, heads = 4, D = 64, dim = heads * D;
  const size_t count = static_cast<size_t>(n) * dim;
  const float eps = 1e-6f, base = 1e6f;
  Buffer pos = upload(*ctx, std::vector<int32_t>{0, 1, 2, 77, 1000, 39999});
  Buffer slots = upload(*ctx, std::vector<int32_t>{5, 16, -1, 31, 0, 9});  // -1 writes nothing
  for (DType t : {DType::kF16, DType::kBF16}) {
    Buffer x = upload(*ctx, random_values(t, count, 1)), y = upload(*ctx, random_values(t, count, 2));
    Buffer w = upload(*ctx, random_values(t, dim, 3)), h = upload(*ctx, random_values(t, count, 1));
    const auto room = [&] { return upload(*ctx, std::vector<uint16_t>(count, 0)); };
    Buffer sum = room(), norm = room(), fused_norm = room(), normed = room(), turned = room(), fused = room();
    Buffer angles = ctx->allocate(static_cast<size_t>(n) * D * 4);
    std::vector<float> freq(D / 2);
    for (int i = 0; i < D / 2; ++i) freq[i] = 1.0f / std::pow(base, static_cast<float>(2 * i) / static_cast<float>(D));
    Buffer table = upload(*ctx, freq);
    KvPool pool;
    pool.layers = 1;
    pool.num_blocks = 2;
    pool.kv_heads = heads;
    pool.block_size = 16;
    pool.head_dim = D;
    pool.dtype = t;
    const size_t pool_count = 2 * 2 * 16 * static_cast<size_t>(dim);
    KvPool fused_pool = pool;
    pool.base = upload(*ctx, std::vector<uint16_t>(pool_count, 0));
    fused_pool.base = upload(*ctx, std::vector<uint16_t>(pool_count, 0));

    auto s = ctx->new_stream();
    add(*ctx, *s, t, x, y, count, sum);
    rope_angles(*ctx, *s, pos, n, table, D / 2, 1.0f, angles);
    rms_norm(*ctx, *s, t, x, n * heads, D, w, t, eps, normed);
    s->barrier();
    rms_norm(*ctx, *s, t, sum, n, dim, w, t, eps, norm);
    add_rms_norm(*ctx, *s, t, h, y, n, dim, w, t, eps, fused_norm);
    rope(*ctx, *s, t, normed, n, heads, D, pos, base, turned);
    norm_rope(*ctx, *s, t, x, n, heads, D, w, t, eps, angles, D / 2, fused);
    norm_rope_kv_write(*ctx, *s, fused_pool, 0, x, y, n, w, t, eps, angles, D / 2, slots);
    s->barrier();
    kv_write(*ctx, *s, pool, 0, turned, y, slots, n);
    ASSERT_TRUE(s->wait(&err)) << err;

    const auto same = [&](Buffer got, Buffer want, size_t len, const char *what) {
      const auto *g = static_cast<const uint16_t *>(ctx->contents(got));
      const auto *r = static_cast<const uint16_t *>(ctx->contents(want));
      const float rel = t == DType::kF16 ? 4e-3f : 3.2e-2f;
      for (size_t i = 0; i < len; ++i) {
        const float v = decode(t, r[i]);
        // A rotation subtracts two rounded values, so its error follows their size (about 6), not the result's.
        ASSERT_NEAR(decode(t, g[i]), v, rel * std::max(std::fabs(v), 6.0f)) << what << " element " << i;
      }
    };
    same(h, sum, count, "add_rms_norm h");
    same(fused_norm, norm, count, "add_rms_norm");
    same(fused, turned, count, "norm_rope");
    same(fused_pool.base, pool.base, pool_count, "norm_rope_kv_write");
  }
}
