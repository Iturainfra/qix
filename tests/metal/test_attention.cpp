// rope, kv_write and paged_attention (csrc/metal/attention.cpp) against float CPU references.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

uint16_t to_bits(DType dt, float f) {
  if (dt == DType::kF16) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
  }
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
}

float from_bits(DType dt, uint16_t b) {
  if (dt == DType::kF16) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
  }
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Half of one unit in the last place, relative: the error of one rounding to dt.
double half_ulp(DType dt) { return dt == DType::kF16 ? std::ldexp(1.0, -11) : std::ldexp(1.0, -8); }

// Fills `n` values of dt in a device buffer with uniform values in [-amp, amp]; returns the rounded floats.
std::vector<float> fill_random(MetalContext &ctx, Buffer b, DType dt, size_t n, float amp, std::mt19937 &rng) {
  std::uniform_real_distribution<float> u(-amp, amp);
  auto *p = static_cast<uint16_t *>(ctx.contents(b));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    p[i] = to_bits(dt, u(rng));
    out[i] = from_bits(dt, p[i]);
  }
  return out;
}

Buffer ints(MetalContext &ctx, const std::vector<int32_t> &v) {
  Buffer b = ctx.allocate(std::max<size_t>(4, v.size() * 4));
  std::memcpy(ctx.contents(b), v.data(), v.size() * 4);
  return b;
}

// `v` in a device buffer of f16, bf16 or f32.
Buffer floats(MetalContext &ctx, const std::vector<float> &v, DType dt) {
  Buffer b = ctx.allocate(v.size() * dtype_size(dt));
  if (dt == DType::kF32)
    std::memcpy(ctx.contents(b), v.data(), v.size() * 4);
  else
    for (size_t i = 0; i < v.size(); ++i) static_cast<uint16_t *>(ctx.contents(b))[i] = to_bits(dt, v[i]);
  return b;
}

// A paged pool with a CPU mirror of one layer. Every slot starts as NaN, so a read of a slot nobody
// wrote shows up as NaN in the output.
struct PoolFixture {
  MetalContext &ctx;
  KvPool pool;
  int layer;
  std::vector<float> mk, mv;  // mirror of the layer's K and V planes
  std::vector<int> free_blocks;

  PoolFixture(MetalContext &c, DType dt, int layers, int layer_, int num_blocks, int kv_heads, int bs, int D,
              std::mt19937 &rng)
      : ctx(c), layer(layer_) {
    pool.layers = layers;
    pool.num_blocks = num_blocks;
    pool.kv_heads = kv_heads;
    pool.block_size = bs;
    pool.head_dim = D;
    pool.dtype = dt;
    const size_t elems = static_cast<size_t>(layers) * 2 * plane();
    pool.base = ctx.allocate(elems * 2);
    auto *p = static_cast<uint16_t *>(ctx.contents(pool.base));
    const uint16_t nan = dt == DType::kF16 ? 0x7E00 : 0x7FC0;
    std::fill(p, p + elems, nan);
    mk.assign(plane(), NAN);
    mv.assign(plane(), NAN);
    for (int i = 0; i < num_blocks; ++i) free_blocks.push_back(i);
    std::shuffle(free_blocks.begin(), free_blocks.end(), rng);
  }
  size_t plane() const {
    return static_cast<size_t>(pool.num_blocks) * pool.kv_heads * pool.block_size * pool.head_dim;
  }
  size_t index(int slot, int h) const {
    const int blk = slot / pool.block_size, off = slot % pool.block_size;
    return ((static_cast<size_t>(blk) * pool.kv_heads + h) * pool.block_size + off) * pool.head_dim;
  }
  int take() {
    const int b = free_blocks.back();
    free_blocks.pop_back();
    return b;
  }
  // Writes one token's K and V (rounded floats [kv_heads, D]) into the pool directly and into the mirror.
  void host_write(int slot, const std::vector<float> &k, const std::vector<float> &v) {
    auto *p = static_cast<uint16_t *>(ctx.contents(pool.base));
    const size_t layer_off = static_cast<size_t>(layer) * 2 * plane();
    for (int h = 0; h < pool.kv_heads; ++h)
      for (int d = 0; d < pool.head_dim; ++d) {
        const size_t i = index(slot, h) + d;
        p[layer_off + i] = to_bits(pool.dtype, k[h * pool.head_dim + d]);
        p[layer_off + plane() + i] = to_bits(pool.dtype, v[h * pool.head_dim + d]);
        mk[i] = k[h * pool.head_dim + d];
        mv[i] = v[h * pool.head_dim + d];
      }
  }
};

// One row of a batch: `existing` positions already in the pool, `fresh` new tokens after them.
// The first `share` blocks are row `share_from`'s blocks.
struct RowSpec {
  int existing;
  int fresh;
  int share_from = -1;
  int share = 0;
};

struct Built {
  std::vector<int32_t> table, query_start, positions, slots;
  std::vector<int> row_of;
  int max_blocks = 0, max_seq_len = 0;
};

Built build_rows(PoolFixture &f, const std::vector<RowSpec> &rows, int max_blocks, int poison_block, std::mt19937 &rng) {
  Built b;
  b.max_blocks = max_blocks;
  const int bs = f.pool.block_size, D = f.pool.head_dim, kvh = f.pool.kv_heads;
  b.table.assign(rows.size() * max_blocks, poison_block);
  b.query_start.push_back(0);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  auto rnd = [&]() {
    std::vector<float> x(static_cast<size_t>(kvh) * D);
    for (float &e : x) e = from_bits(f.pool.dtype, to_bits(f.pool.dtype, u(rng)));
    return x;
  };
  for (size_t r = 0; r < rows.size(); ++r) {
    const RowSpec &s = rows[r];
    const int len = s.existing + s.fresh;
    const int nblk = (len + bs - 1) / bs;
    EXPECT_LE(nblk, max_blocks);
    for (int i = 0; i < nblk; ++i)
      b.table[r * max_blocks + i] = i < s.share ? b.table[s.share_from * max_blocks + i] : f.take();
    for (int p = s.share * bs; p < s.existing; ++p) f.host_write(b.table[r * max_blocks + p / bs] * bs + p % bs, rnd(), rnd());
    for (int p = s.existing; p < len; ++p) {
      b.positions.push_back(p);
      b.slots.push_back(b.table[r * max_blocks + p / bs] * bs + p % bs);
      b.row_of.push_back(static_cast<int>(r));
    }
    b.query_start.push_back(static_cast<int32_t>(b.positions.size()));
    b.max_seq_len = std::max(b.max_seq_len, len);
  }
  return b;
}

// Writes the batch's new K/V with kv_write, runs paged_attention, and checks every output against a
// double-precision reference over the CPU mirror. A window w makes position P read P - w + 1 .. P. A sink adds
// exp(sinks[head]) to that head's softmax denominator.
void run_and_check(MetalContext &ctx, PoolFixture &f, Built &b, int heads, bool decode_only, std::mt19937 &rng,
                   const char *what, int window = 0, const std::vector<float> &sinks = {},
                   DType sinks_dtype = DType::kBF16) {
  const DType dt = f.pool.dtype;
  const int D = f.pool.head_dim, kvh = f.pool.kv_heads, G = heads / kvh, bs = f.pool.block_size;
  const int n = static_cast<int>(b.positions.size());
  Buffer q = ctx.allocate(static_cast<size_t>(n) * heads * D * 2);
  Buffer k = ctx.allocate(static_cast<size_t>(n) * kvh * D * 2);
  Buffer v = ctx.allocate(static_cast<size_t>(n) * kvh * D * 2);
  Buffer out = ctx.allocate(static_cast<size_t>(n) * heads * D * 2);
  const std::vector<float> qf = fill_random(ctx, q, dt, static_cast<size_t>(n) * heads * D, 2.0f, rng);
  const std::vector<float> kf = fill_random(ctx, k, dt, static_cast<size_t>(n) * kvh * D, 1.0f, rng);
  const std::vector<float> vf = fill_random(ctx, v, dt, static_cast<size_t>(n) * kvh * D, 1.0f, rng);
  for (int t = 0; t < n; ++t)
    for (int h = 0; h < kvh; ++h)
      for (int d = 0; d < D; ++d) {
        const size_t i = f.index(b.slots[t], h) + d;
        f.mk[i] = kf[(static_cast<size_t>(t) * kvh + h) * D + d];
        f.mv[i] = vf[(static_cast<size_t>(t) * kvh + h) * D + d];
      }
  Buffer table = ints(ctx, b.table), qs = ints(ctx, b.query_start), pos = ints(ctx, b.positions),
         slots = ints(ctx, b.slots);
  PagedBatch pb;
  pb.block_table = table;
  pb.query_start = qs;
  pb.positions = pos;
  pb.rows = static_cast<int>(b.query_start.size()) - 1;
  pb.max_blocks = b.max_blocks;
  pb.tokens = n;
  pb.max_seq_len = b.max_seq_len;
  pb.decode_only = decode_only;
  pb.window = window;
  std::vector<double> sink_logit(heads, -1e300);
  if (!sinks.empty()) {
    pb.sinks = floats(ctx, sinks, sinks_dtype);
    pb.sinks_dtype = sinks_dtype;
    for (int h = 0; h < heads; ++h)
      sink_logit[h] = sinks_dtype == DType::kF32 ? sinks[h] : from_bits(sinks_dtype, to_bits(sinks_dtype, sinks[h]));
  }
  auto s = ctx.new_stream();
  kv_write(ctx, *s, f.pool, f.layer, k, v, slots, n);
  s->barrier();
  paged_attention(ctx, *s, dt, f.pool, f.layer, pb, q, heads, out);
  std::string err;
  ASSERT_TRUE(s->wait(&err)) << err;

  const auto *o = static_cast<const uint16_t *>(ctx.contents(out));
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  double worst = 0.0;
  int bad = 0;
  for (int t = 0; t < n; ++t) {
    const int r = b.row_of[t], P = b.positions[t];
    for (int hq = 0; hq < heads; ++hq) {
      const int h = hq / G;
      const int first = window > 0 ? std::max(0, P + 1 - window) : 0;
      std::vector<double> w(P + 1, 0.0);
      double mx = sink_logit[hq];
      for (int p = first; p <= P; ++p) {
        const size_t base = f.index(b.table[r * b.max_blocks + p / bs] * bs + p % bs, h);
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += double(qf[(static_cast<size_t>(t) * heads + hq) * D + d]) * f.mk[base + d];
        w[p] = dot * scale;
        mx = std::max(mx, w[p]);
      }
      double sum = std::exp(sink_logit[hq] - mx);
      for (int p = first; p <= P; ++p) sum += (w[p] = std::exp(w[p] - mx));
      for (int d = 0; d < D; ++d) {
        double ref = 0;
        for (int p = first; p <= P; ++p)
          ref += w[p] * f.mv[f.index(b.table[r * b.max_blocks + p / bs] * bs + p % bs, h) + d];
        ref /= sum;
        const double got = from_bits(dt, o[(static_cast<size_t>(t) * heads + hq) * D + d]);
        // One rounding of the float result to dt (half an ulp of |ref|), plus 1e-4 of slack for float
        // accumulation over <= 1001 keys and fast exp2; both are far below the next ulp of dt.
        const double tol = half_ulp(dt) * std::fabs(ref) + 1e-4;
        const double e = std::fabs(got - ref);
        if (!(e <= tol) && bad++ < 5)
          ADD_FAILURE() << what << " token " << t << " head " << hq << " dim " << d << ": got " << got << " ref " << ref;
        if (e > worst || std::isnan(e)) worst = std::isnan(e) ? INFINITY : std::max(worst, e);
      }
    }
  }
  EXPECT_EQ(bad, 0) << what << ": worst error " << worst;
  std::printf("[ %s ] worst abs error %.3g\n", what, worst);
}

// Points every block that no query of its row can see at the NaN block: an executor may free those, so
// paged_attention must not let them reach the output.
void drop_blocks_outside_the_window(const PoolFixture &f, Built &b, int window, int poison_block) {
  for (size_t r = 0; r + 1 < b.query_start.size(); ++r) {
    const int oldest = std::max(0, b.positions[b.query_start[r]] + 1 - window);
    for (int i = 0; i < oldest / f.pool.block_size; ++i) b.table[r * b.max_blocks + i] = poison_block;
  }
}

// One rotated query on the CPU: the RMS norm when `weight` is not empty, then the first 2 * pairs dimensions
// rotate (i with i + pairs) by position * inv[i], cos and sin times `scale`, and the rest pass through.
std::vector<double> rotate_ref(const std::vector<float> &x, const std::vector<float> &weight, float eps, int position,
                               const std::vector<float> &inv, float scale) {
  const size_t D = x.size(), pairs = inv.size();
  std::vector<double> y(x.begin(), x.end());
  if (!weight.empty()) {
    double sq = 0;
    for (float e : x) sq += double(e) * e;
    const double s = 1.0 / std::sqrt(sq / static_cast<double>(D) + eps);
    for (size_t i = 0; i < D; ++i) y[i] *= s * weight[i];
  }
  std::vector<double> out = y;
  for (size_t i = 0; i < pairs; ++i) {
    const double theta = double(static_cast<float>(position) * inv[i]);
    const double c = std::cos(theta) * scale, s = std::sin(theta) * scale;
    out[i] = y[i] * c - y[i + pairs] * s;
    out[i + pairs] = y[i + pairs] * c + y[i] * s;
  }
  return out;
}

}  // namespace

// Mixed prefill, chunked prefill and decode rows, then a decode-only batch long enough to split, over a
// scattered block table whose unused entries and slots are NaN. Rows share prefix blocks in both batches.
TEST(MetalAttention, PagedAttentionMatchesTheReferenceForMixedAndDecodeBatches) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  struct Case {
    DType dt;
    int heads, kv_heads;
  };
  for (const Case c : {Case{DType::kBF16, 32, 8}, Case{DType::kF16, 32, 8}, Case{DType::kBF16, 4, 4},
                       Case{DType::kF16, 4, 4}}) {
    std::mt19937 rng(1234 + c.heads + static_cast<int>(c.dt));
    PoolFixture f(*ctx, c.dt, /*layers=*/2, /*layer=*/1, /*num_blocks=*/100, c.kv_heads, /*bs=*/16, /*D=*/128, rng);
    const int poison = f.take();  // never written: NaN
    const std::string tag = std::string(c.dt == DType::kBF16 ? "bf16" : "f16") + " " + std::to_string(c.heads) + "/" +
                            std::to_string(c.kv_heads);
    {
      // Fresh prefill of 37; chunk 41..60 after 41 cached; decode at 75; decode at 50; a chunk 32..45 that
      // reads row 3's first two blocks.
      Built b = build_rows(f, {{0, 37}, {41, 20}, {75, 1}, {50, 1}, {32, 14, 3, 2}}, 8, poison, rng);
      run_and_check(*ctx, f, b, c.heads, false, rng, (tag + " general").c_str());
    }
    {
      // Decode rows: 1000 cached keys, 3 cached keys, and 300 cached keys whose first 10 blocks are row 0's.
      Built b = build_rows(f, {{1000, 1}, {3, 1}, {300, 1, 0, 10}}, 63, poison, rng);
      run_and_check(*ctx, f, b, c.heads, true, rng, (tag + " decode").c_str());
    }
  }
}

// rope against the transformers formula, and kv_write: a -1 slot writes nothing, other layers and
// slots stay untouched. Also: an unsupported head_dim and dtype throw std::invalid_argument.
TEST(MetalAttention, RopeMatchesHuggingFaceAndKvWriteSkipsNegativeSlots) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  std::mt19937 rng(7);
  const int n = 5, heads = 3, D = 128;
  const float base = 1e6f;
  const std::vector<int32_t> positions = {0, 1, 17, 4095, 40000};
  for (DType dt : {DType::kBF16, DType::kF16}) {
    Buffer x = ctx->allocate(n * heads * D * 2), out = ctx->allocate(n * heads * D * 2);
    const std::vector<float> xf = fill_random(*ctx, x, dt, n * heads * D, 1.0f, rng);
    Buffer pos = ints(*ctx, positions);
    auto s = ctx->new_stream();
    rope(*ctx, *s, dt, x, n, heads, D, pos, base, out);
    ASSERT_TRUE(s->wait(&err)) << err;
    const auto *o = static_cast<const uint16_t *>(ctx->contents(out));
    int bad = 0;
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < heads; ++h)
        for (int i = 0; i < D; ++i) {
          // transformers: inv_freq = 1 / base ** (arange(0, D, 2).float() / D), freqs = t * inv_freq in
          // float32, emb = cat(freqs, freqs), out = x * cos + rotate_half(x) * sin.
          const int f = i % (D / 2);
          const float inv_freq = 1.0f / std::pow(base, static_cast<float>(2 * f) / static_cast<float>(D));
          const float theta = static_cast<float>(positions[t]) * inv_freq;
          const size_t row = (static_cast<size_t>(t) * heads + h) * D;
          const double rot = i < D / 2 ? -double(xf[row + i + D / 2]) : double(xf[row + i - D / 2]);
          const double ref = xf[row + i] * std::cos(double(theta)) + rot * std::sin(double(theta));
          // One rounding to dt, plus 1e-5 for float trig and products.
          const double e = std::fabs(from_bits(dt, o[row + i]) - ref);
          if (!(e <= half_ulp(dt) * std::fabs(ref) + 1e-5) && bad++ < 5)
            ADD_FAILURE() << "rope t " << t << " h " << h << " i " << i << " got " << from_bits(dt, o[row + i])
                          << " ref " << ref;
        }
    EXPECT_EQ(bad, 0);
  }

  // kv_write into layer 1 of a 2-layer pool: 4 blocks, 2 kv heads, block 16, D 128.
  const DType dt = DType::kBF16;
  KvPool pool;
  pool.layers = 2;
  pool.num_blocks = 4;
  pool.kv_heads = 2;
  pool.block_size = 16;
  pool.head_dim = D;
  pool.dtype = dt;
  const size_t plane = static_cast<size_t>(pool.num_blocks) * pool.kv_heads * pool.block_size * D;
  pool.base = ctx->allocate(2 * 2 * plane * 2);
  const std::vector<int32_t> slots = {5, -1, 63, 16};
  const int tokens = static_cast<int>(slots.size());
  Buffer k = ctx->allocate(tokens * pool.kv_heads * D * 2), v = ctx->allocate(tokens * pool.kv_heads * D * 2);
  fill_random(*ctx, k, dt, tokens * pool.kv_heads * D, 1.0f, rng);
  fill_random(*ctx, v, dt, tokens * pool.kv_heads * D, 1.0f, rng);
  Buffer sl = ints(*ctx, slots);
  auto s = ctx->new_stream();
  kv_write(*ctx, *s, pool, 1, k, v, sl, tokens);
  ASSERT_TRUE(s->wait(&err)) << err;
  const auto *pk = static_cast<const uint16_t *>(ctx->contents(k));
  const auto *pv = static_cast<const uint16_t *>(ctx->contents(v));
  const auto *pp = static_cast<const uint16_t *>(ctx->contents(pool.base));
  std::vector<uint16_t> want(2 * 2 * plane, 0);
  for (int t = 0; t < tokens; ++t) {
    if (slots[t] < 0) continue;
    const int blk = slots[t] / pool.block_size, off = slots[t] % pool.block_size;
    for (int h = 0; h < pool.kv_heads; ++h)
      for (int d = 0; d < D; ++d) {
        const size_t dst = 2 * plane + ((static_cast<size_t>(blk) * pool.kv_heads + h) * pool.block_size + off) * D + d;
        const size_t src = (static_cast<size_t>(t) * pool.kv_heads + h) * D + d;
        want[dst] = pk[src];
        want[dst + plane] = pv[src];
      }
  }
  size_t diff = 0;
  for (size_t i = 0; i < want.size(); ++i) diff += pp[i] != want[i];
  EXPECT_EQ(diff, 0u) << "kv_write: pool elements that differ from the expected layout";

  PagedBatch pb;
  pb.rows = 1;
  pb.tokens = 1;
  pb.max_blocks = 1;
  pb.block_table = pb.query_start = pb.positions = sl;
  pool.head_dim = 96;
  auto s2 = ctx->new_stream();
  EXPECT_THROW(paged_attention(*ctx, *s2, dt, pool, 1, pb, k, 2, k), std::invalid_argument);
  EXPECT_THROW(rope(*ctx, *s2, DType::kF32, k, 1, 1, D, sl, base, v), std::invalid_argument);
}

// Rotation as data, against mlx-lm's own output (mlx_lm/models/rope_utils.py, run on the CPU): a YaRN table
// with its attention factor, and 32 rotated pairs of a 256-wide head. Both with an empty norm weight. Then
// the norm before a partial rotation, and its KV write, against a CPU loop.
TEST(MetalAttention, RotationTablesAndPartialRotationMatchMlx) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  // YaRN: theta 150000, factor 32, beta_fast 32, beta_slow 1, original 4096, head_dim 64.
  const std::vector<float> yarn = {
      1.f, 0.689044297f, 0.47478205f, 0.327145875f, 0.225418001f, 0.155322984f, 0.107024424f, 0.0737445652f,
      0.0508132726f, 0.0316207521f, 0.0194509663f, 0.0117921904f, 0.00701571442f, 0.00406955509f, 0.00227727182f,
      0.00120613095f, 0.000580947439f, 0.000227947821f, 3.83088118e-05f, 2.63964685e-05f, 1.8188337e-05f,
      1.25325696e-05f, 8.63549667e-06f, 5.95023948e-06f, 4.09997801e-06f, 2.82506676e-06f, 1.94659606e-06f,
      1.34129107e-06f, 9.24208848e-07f, 6.36820914e-07f, 4.38797798e-07f, 3.02351168e-07f};
  std::vector<float> partial(32);  // theta 1e7 over the 64 rotated dimensions
  for (int i = 0; i < 32; ++i) partial[i] = 1.0f / std::pow(1e7f, static_cast<float>(2 * i) / 64.0f);
  struct Golden {
    const char *what;
    const std::vector<float> &inv;
    float scale;
    int D, position;
    std::vector<std::pair<int, double>> want;
  };
  const Golden goldens[] = {
      {"yarn", yarn, 1.3465735902799727f, 64, 5000,
       {{0, -0.65509284}, {1, -0.6772638}, {7, -1.195519}, {16, -0.52472544}, {31, 0.5034377}, {32, 0.91967487},
        {33, -0.15152915}, {48, -0.73911899}, {63, 1.0106924}}},
      {"partial", partial, 1.0f, 256, 12345,
       {{0, -0.45624119}, {1, -0.51364255}, {17, 0.44270271}, {31, 0.37346706}, {32, 0.70354033}, {33, -0.042382896},
        {63, 0.75076455}, {64, 0.0}, {65, -0.75}, {128, 0.75}, {255, -0.25}}}};
  for (DType dt : {DType::kBF16, DType::kF16}) {
    for (const Golden &g : goldens) {
      const int D = g.D, pairs = static_cast<int>(g.inv.size()), heads = 3;
      Buffer x = ctx->allocate(heads * D * 2), out = ctx->allocate(heads * D * 2);
      auto *px = static_cast<uint16_t *>(ctx->contents(x));
      for (int i = 0; i < heads * D; ++i) px[i] = to_bits(dt, static_cast<float>(((i % D) * 7) % 13 - 6) / 8.0f);
      Buffer inv = ctx->allocate(pairs * 4), angles = ctx->allocate(pairs * 2 * 4), pos = ints(*ctx, {g.position});
      std::memcpy(ctx->contents(inv), g.inv.data(), pairs * 4);
      auto s = ctx->new_stream();
      rope_angles(*ctx, *s, pos, 1, inv, pairs, g.scale, angles);
      s->barrier();
      norm_rope(*ctx, *s, dt, x, 1, heads, D, Buffer{}, dt, 0.0f, angles, pairs, out);
      ASSERT_TRUE(s->wait(&err)) << err;
      const auto *o = static_cast<const uint16_t *>(ctx->contents(out));
      for (int h = 0; h < heads; ++h)
        for (const auto &[i, want] : g.want)
          // One rounding to dt, plus 2e-5 for float trig here and in mlx.
          EXPECT_NEAR(from_bits(dt, o[h * D + i]), want, half_ulp(dt) * std::fabs(want) + 2e-5)
              << g.what << " head " << h << " dim " << i;
    }

    // Norm, then 32 rotated pairs, for q and for the KV write.
    std::mt19937 rng(11);
    const int n = 2, kvh = 2, D = 256, pairs = 32;
    const float eps = 1e-6f;
    const std::vector<int32_t> positions = {3, 40001}, slots = {17, 2};
    Buffer k = ctx->allocate(n * kvh * D * 2), v = ctx->allocate(n * kvh * D * 2), out = ctx->allocate(n * kvh * D * 2);
    Buffer weight = ctx->allocate(D * 2), inv = ctx->allocate(pairs * 4), angles = ctx->allocate(n * pairs * 2 * 4);
    const std::vector<float> kf = fill_random(*ctx, k, dt, n * kvh * D, 1.0f, rng);
    fill_random(*ctx, v, dt, n * kvh * D, 1.0f, rng);
    const std::vector<float> wf = fill_random(*ctx, weight, dt, D, 2.0f, rng);
    std::memcpy(ctx->contents(inv), partial.data(), pairs * 4);
    KvPool pool;
    pool.layers = 1;
    pool.num_blocks = 2;
    pool.kv_heads = kvh;
    pool.block_size = 16;
    pool.head_dim = D;
    pool.dtype = dt;
    const size_t plane = static_cast<size_t>(2 * kvh * 16) * D;
    pool.base = ctx->allocate(2 * plane * 2);
    Buffer pos = ints(*ctx, positions), sl = ints(*ctx, slots);
    auto s = ctx->new_stream();
    rope_angles(*ctx, *s, pos, n, inv, pairs, 1.0f, angles);
    s->barrier();
    norm_rope(*ctx, *s, dt, k, n, kvh, D, weight, dt, eps, angles, pairs, out);
    norm_rope_kv_write(*ctx, *s, pool, 0, k, v, n, weight, dt, eps, angles, pairs, sl);
    ASSERT_TRUE(s->wait(&err)) << err;
    const auto *o = static_cast<const uint16_t *>(ctx->contents(out));
    const auto *pk = static_cast<const uint16_t *>(ctx->contents(pool.base));
    const auto *pv = static_cast<const uint16_t *>(ctx->contents(v));
    int bad = 0;
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < kvh; ++h) {
        const std::vector<float> x(kf.begin() + (t * kvh + h) * D, kf.begin() + (t * kvh + h + 1) * D);
        const std::vector<double> ref = rotate_ref(x, wf, eps, positions[t], partial, 1.0f);
        const size_t slot = static_cast<size_t>((slots[t] / 16 * kvh + h) * 16 + slots[t] % 16) * D;
        for (int i = 0; i < D; ++i) {
          const size_t at = static_cast<size_t>(t * kvh + h) * D + i;
          // Two roundings to dt (after the norm and after the rotation), plus float trig.
          const double tol = 3 * half_ulp(dt) * std::max(std::fabs(ref[i]), 2.0);
          bad += !(std::fabs(from_bits(dt, o[at]) - ref[i]) <= tol);
          bad += pk[slot + i] != o[at];
          bad += pk[plane + slot + i] != pv[at];
        }
      }
    EXPECT_EQ(bad, 0) << "norm_rope with a partial rotation, or its KV write";
    EXPECT_THROW(norm_rope(*ctx, *s, dt, k, n, kvh, D, weight, dt, eps, angles, D / 2 + 1, out), std::invalid_argument);
  }
}

// A sliding window that starts inside a block, for a chunked prefill row, a fresh prompt longer than the
// window and a decode row in one batch, then decode-only rows long enough to split. The head shapes are
// 7 query heads per kv head (128 wide), 8 per kv head (64 wide) and 256 wide, with and without a window.
// The 64 / 8 x 64 shapes also run with a sink logit per head, and against mlx's own sink output.
TEST(MetalAttention, PagedAttentionReadsTheWindowForEveryHeadShape) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  struct Shape {
    DType dt;
    int heads, kv_heads, D;
  };
  for (const Shape c : {Shape{DType::kBF16, 28, 4, 128}, Shape{DType::kF16, 64, 8, 64},
                        Shape{DType::kBF16, 64, 8, 64}, Shape{DType::kBF16, 16, 4, 256},
                        Shape{DType::kF16, 6, 2, 256}}) {
    const std::string tag = std::string(c.dt == DType::kBF16 ? "bf16" : "f16") + " " + std::to_string(c.heads) + "/" +
                            std::to_string(c.kv_heads) + " x " + std::to_string(c.D);
    for (int window : {0, 40, 128}) {
      std::mt19937 rng(99 + c.heads + c.D + window);
      PoolFixture f(*ctx, c.dt, /*layers=*/1, /*layer=*/0, /*num_blocks=*/120, c.kv_heads, /*bs=*/16, c.D, rng);
      const int poison = f.take();
      const std::string name = tag + " window " + std::to_string(window);
      {
        // Chunk 90..110 after 90 cached, a fresh prompt of 190, and a decode row at position 200.
        Built b = build_rows(f, {{90, 21}, {0, 190}, {200, 1}}, 16, poison, rng);
        if (window > 0) drop_blocks_outside_the_window(f, b, window, poison);
        run_and_check(*ctx, f, b, c.heads, false, rng, (name + " general").c_str(), window);
      }
      {
        Built b = build_rows(f, {{600, 1}, {3, 1}}, 38, poison, rng);
        if (window > 0) drop_blocks_outside_the_window(f, b, window, poison);
        run_and_check(*ctx, f, b, c.heads, true, rng, (name + " decode").c_str(), window);
      }
      if (c.heads != 64) continue;
      // Sinks beside scores of the same size: some heads ignore theirs, others put most of the weight there.
      std::vector<float> sinks(c.heads);
      for (int h = 0; h < c.heads; ++h) sinks[h] = static_cast<float>(h * 7 % 23) / 2.0f - 2.5f;
      const DType st = c.dt == DType::kF16 ? DType::kF16 : window == 40 ? DType::kF32 : DType::kBF16;
      {
        Built b = build_rows(f, {{90, 21}, {0, 60}}, 16, poison, rng);
        if (window > 0) drop_blocks_outside_the_window(f, b, window, poison);
        run_and_check(*ctx, f, b, c.heads, false, rng, (name + " general sink").c_str(), window, sinks, st);
      }
      {
        Built b = build_rows(f, {{200, 1}, {3, 1}}, 16, poison, rng);
        if (window > 0) drop_blocks_outside_the_window(f, b, window, poison);
        run_and_check(*ctx, f, b, c.heads, true, rng, (name + " decode sink").c_str(), window, sinks, st);
      }
    }
  }

  // Golden values of mx.fast.scaled_dot_product_attention(sinks=) with mlx-lm's window mask (128), for 64 heads,
  // 8 kv heads, head_dim 64 and 200 positions of the integer patterns below. A chunk of positions 50 .. 199 and
  // a decode row at 199 in one batch, then the decode row alone.
  const DType dt = DType::kBF16;
  const int heads = 64, kvh = 8, D = 64, len = 200, cached = 50;
  std::mt19937 rng(5);
  PoolFixture f(*ctx, dt, 1, 0, 13, kvh, 16, D, rng);
  auto q_of = [](int p, int h, int d) { return static_cast<float>((p * 3 + h * 5 + d * 7) % 17 - 8) / 8.0f; };
  std::vector<int32_t> table(13);
  for (int i = 0; i < 13; ++i) table[i] = f.take();
  for (int p = 0; p < len; ++p) {
    std::vector<float> k(kvh * D), v(kvh * D);
    for (int h = 0; h < kvh; ++h)
      for (int d = 0; d < D; ++d) {
        k[h * D + d] = static_cast<float>((p * 5 + h * 3 + d * 11) % 13 - 6) / 8.0f;
        v[h * D + d] = static_cast<float>((p * 7 + h + d * 3) % 11 - 5) / 4.0f;
      }
    f.host_write(table[p / 16] * 16 + p % 16, k, v);
  }
  std::vector<float> sinks(heads);
  for (int h = 0; h < heads; ++h) sinks[h] = static_cast<float>(h * 7 % 23) / 2.0f - 2.5f;
  struct Golden {
    int pos, head, dim;
    double want;
  };
  const Golden goldens[] = {{50, 13, 0, -3.9875929e-05},  {50, 36, 31, -2.0082787e-05}, {130, 3, 63, -0.00030657637},
                            {130, 59, 0, -0.00030718197}, {199, 13, 5, 0.00011831205},  {199, 3, 33, -8.1194237e-05},
                            {199, 36, 63, -0.0002943791}, {199, 0, 0, 0.0061921305}};
  for (bool decode_only : {false, true}) {
    // The query tokens' positions, row by row.
    std::vector<int32_t> positions, query_start = {0}, blocks = table;
    if (!decode_only) {
      for (int p = cached; p < len; ++p) positions.push_back(p);
      query_start.push_back(static_cast<int32_t>(positions.size()));
      blocks.insert(blocks.end(), table.begin(), table.end());
    }
    positions.push_back(len - 1);
    query_start.push_back(static_cast<int32_t>(positions.size()));
    const int n = static_cast<int>(positions.size());
    Buffer q = ctx->allocate(static_cast<size_t>(n) * heads * D * 2), out = ctx->allocate(static_cast<size_t>(n) * heads * D * 2);
    auto *pq = static_cast<uint16_t *>(ctx->contents(q));
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < heads; ++h)
        for (int d = 0; d < D; ++d) pq[(static_cast<size_t>(t) * heads + h) * D + d] = to_bits(dt, q_of(positions[t], h, d));
    PagedBatch b;
    Buffer bt = ints(*ctx, blocks), qs = ints(*ctx, query_start), pos = ints(*ctx, positions);
    b.block_table = bt;
    b.query_start = qs;
    b.positions = pos;
    b.rows = static_cast<int>(query_start.size()) - 1;
    b.max_blocks = 13;
    b.tokens = n;
    b.max_seq_len = len;
    b.decode_only = decode_only;
    b.window = 128;
    b.sinks = floats(*ctx, sinks, dt);
    auto s = ctx->new_stream();
    paged_attention(*ctx, *s, dt, f.pool, 0, b, q, heads, out);
    ASSERT_TRUE(s->wait(&err)) << err;
    const auto *o = static_cast<const uint16_t *>(ctx->contents(out));
    int checked = 0;
    for (int t = 0; t < n; ++t)
      for (const Golden &g : goldens) {
        if (positions[t] != g.pos) continue;
        ++checked;
        EXPECT_NEAR(from_bits(dt, o[(static_cast<size_t>(t) * heads + g.head) * D + g.dim]), g.want,
                    half_ulp(dt) * std::fabs(g.want) + 1e-6)
            << (decode_only ? "decode only" : "mixed") << " token " << t << " position " << g.pos << " head " << g.head
            << " dim " << g.dim;
      }
    EXPECT_EQ(checked, decode_only ? 4 : 12);  // position 199 stands in both rows of the mixed batch
  }
}
