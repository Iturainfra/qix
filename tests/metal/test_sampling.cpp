#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

uint16_t bf16(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

template <typename T>
Buffer upload(MetalContext &ctx, const std::vector<T> &v) {
  Buffer b = ctx.allocate(v.size() * sizeof(T));
  std::memcpy(ctx.contents(b), v.data(), v.size() * sizeof(T));
  return b;
}

// The filtered distribution in double: each filter is a floor on p_i / max p over the whole row.
std::map<int, double> expected(const std::map<int, float> &logits, const SampleRow &r) {
  std::vector<std::pair<double, int>> e;
  double top = -1e30, z = 0;
  for (const auto &[i, x] : logits) top = std::max(top, double{x});
  for (const auto &[i, x] : logits) {
    e.emplace_back(std::exp((x - top) / r.temperature), i);
    z += e.back().first;
  }
  std::sort(e.rbegin(), e.rend());
  double floor = r.min_p;
  if (r.top_k > 0) floor = std::max(floor, e[std::min<size_t>(r.top_k, e.size()) - 1].first);
  if (r.top_p < 1) {
    double acc = 0;
    for (const auto &[v, i] : e) {
      acc += v;
      if (acc >= r.top_p * z) {
        floor = std::max(floor, v);
        break;
      }
    }
  }
  std::map<int, double> out;
  double kept = 0;
  for (const auto &[v, i] : e)
    if (v >= floor) kept += out[i] = v;
  for (auto &[i, v] : out) v /= kept;
  return out;
}

}  // namespace

TEST(MetalSampling, GreedyTiesMaskNanSeedsAndInFlightTokens) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const int vocab = 151936, words = (vocab + 31) / 32, n = 6;
  std::vector<uint16_t> logits(static_cast<size_t>(n) * vocab, bf16(0.0f));
  std::vector<uint32_t> mask(static_cast<size_t>(n) * words, 0xffffffffu);
  auto put = [&](int row, int id, float v) { logits[static_cast<size_t>(row) * vocab + id] = bf16(v); };
  auto ban = [&](int row, int id) { mask[static_cast<size_t>(row) * words + id / 32] &= ~(1u << (id % 32)); };
  put(0, 140000, 5.0f);  // a tie: the lower id wins
  put(0, 77, 5.0f);
  put(1, 3, std::nanf(""));  // NaN is never chosen
  put(1, 151935, 2.0f);
  put(2, 10, 9.0f);  // the mask removes the largest logit
  put(2, 90000, 4.0f);
  ban(2, 10);
  std::vector<SampleRow> rows(n);
  for (int r = 0; r < 3; ++r) rows[r].store_slot = 2 - r;
  // Rows 3 and 4 hold equal settings at different batch places; row 5 differs in the seed only.
  for (int r = 3; r < n; ++r) rows[r] = {1.0f, 0.9f, 0.0f, 50000, 11, 22, 4, -1};
  rows[5].seed_lo = 12;
  Buffer lb = upload(*ctx, logits), mb = upload(*ctx, mask), rb = upload(*ctx, rows);
  Buffer tokens = ctx->allocate(n * 4), again = ctx->allocate(n * 4), last = ctx->allocate(3 * 4);
  Buffer ids = upload(*ctx, std::vector<int32_t>{500, 501, 502, 503});
  Buffer source = upload(*ctx, std::vector<int32_t>{-1, 0, 2, -1});
  auto s = ctx->new_stream();
  sample(*ctx, *s, DType::kBF16, lb, n, vocab, rb, mb, tokens, last);
  s->barrier();
  sample(*ctx, *s, DType::kBF16, lb, n, vocab, rb, mb, again, last);
  resolve_in_flight_tokens(*ctx, *s, ids, source, 4, last);
  // The parallel greedy search takes the same tokens: ties to the lower id, NaN skipped, no mask.
  Buffer found = ctx->allocate(3 * 4), kept = ctx->allocate(4 * 4), scratch = ctx->allocate(argmax_scratch_bytes(3));
  sample_greedy(*ctx, *s, DType::kBF16, lb, 3, vocab, /*store=*/1, scratch, found, kept);
  ASSERT_TRUE(s->wait(&err)) << err;
  const auto *f = static_cast<const int32_t *>(ctx->contents(found));
  EXPECT_EQ((std::vector<int32_t>(f, f + 3)), (std::vector<int32_t>{77, 151935, 10}));
  EXPECT_EQ(std::memcmp(static_cast<const int32_t *>(ctx->contents(kept)) + 1, f, 3 * 4), 0);
  const auto *t = static_cast<const int32_t *>(ctx->contents(tokens));
  EXPECT_EQ(t[0], 77);
  EXPECT_EQ(t[1], 151935);
  EXPECT_EQ(t[2], 90000);
  EXPECT_EQ(std::memcmp(t, ctx->contents(again), n * 4), 0);
  EXPECT_EQ(t[3], t[4]);
  EXPECT_NE(t[3], t[5]);
  const auto *i = static_cast<const int32_t *>(ctx->contents(ids));
  EXPECT_EQ((std::vector<int32_t>(i, i + 4)), (std::vector<int32_t>{500, 90000, 77, 503}));
}

TEST(MetalSampling, DrawsFollowTheFilteredDistribution) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const int vocab = 20000, n = 20000;
  // Nine candidates spread over the row, two of them tied; every other token is far below.
  const std::map<int, float> head{{2, 3.0f},     {900, 2.5f},   {4000, 2.0f},  {7001, 1.5f}, {7002, 1.5f},
                                  {11000, 1.0f}, {15000, 0.5f}, {18000, 0.0f}, {19999, -0.5f}};
  std::vector<uint16_t> one(vocab, bf16(-200.0f));
  for (const auto &[i, x] : head) one[i] = bf16(x);
  std::vector<uint16_t> logits, halves;
  for (int r = 0; r < n; ++r) logits.insert(logits.end(), one.begin(), one.end());
  for (uint16_t u : logits) {  // the same values as f16; all are exact in both types
    const uint32_t b = uint32_t{u} << 16;
    float v;
    std::memcpy(&v, &b, 4);
    const __fp16 h = v;
    std::memcpy(&u, &h, 2);
    halves.push_back(u);
  }
  Buffer lb = upload(*ctx, logits), lh = upload(*ctx, halves);
  const SampleRow settings[] = {
      {1.0f, 1.0f, 0.0f, 4},   // top_k that ends on the tie
      {0.8f, 0.7f, 0.0f, 0},   // top_p
      {1.5f, 0.9f, 0.1f, 6},   // all three
      {1.0f, 1.0f, 0.0f, 0},   // none
  };
  int at = 0;
  for (const SampleRow &base : settings) {
    const bool f16 = at++ % 2 == 1;
    std::vector<SampleRow> rows(n, base);
    for (int r = 0; r < n; ++r) rows[r].seed_lo = r;
    Buffer tokens = ctx->allocate(n * 4), last = ctx->allocate(4);
    auto s = ctx->new_stream();
    sample(*ctx, *s, f16 ? DType::kF16 : DType::kBF16, f16 ? lh : lb, n, vocab, upload(*ctx, rows), Buffer{}, tokens,
           last);
    ASSERT_TRUE(s->wait(&err)) << err;
    std::map<int, int> seen;
    for (int r = 0; r < n; ++r) ++seen[static_cast<const int32_t *>(ctx->contents(tokens))[r]];
    const auto want = expected(head, base);
    for (const auto &[id, count] : seen) ASSERT_TRUE(want.count(id)) << "token " << id << " was filtered out";
    for (const auto &[id, p] : want)
      EXPECT_NEAR(double(seen[id]) / n, p, 4.5 * std::sqrt(p * (1 - p) / n))
          << "token " << id << " top_k " << base.top_k << " top_p " << base.top_p;
  }
}
