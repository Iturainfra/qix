// bench_attention: GPU time of paged_attention for the Qwen3-8B attention shape (32 heads, 8 kv heads,
// head_dim 128, block_size 16), one row, over a scattered block table. Prints one JSON line per case:
//  * gpu_s_median / min / max: one paged_attention per command buffer, over `runs` runs after warmup;
//  * gpu_s_per_op_x36: one command buffer of 36 calls with barriers between them (a forward's layers),
//    divided by 36, median over the same runs. It hides the per-command-buffer start cost.
// Usage: bench_attention [runs] [bf16|f16] [all|decode|prefill]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

constexpr int kHeads = 32, kKvHeads = 8, kHeadDim = 128, kBlock = 16, kLayersPerForward = 36;

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

Buffer ints(MetalContext &ctx, const std::vector<int32_t> &v) {
  Buffer b = ctx.allocate(std::max<size_t>(4, v.size() * 4));
  std::memcpy(ctx.contents(b), v.data(), v.size() * 4);
  return b;
}

void fill(MetalContext &ctx, Buffer b, size_t elems, DType dt, std::mt19937 &rng) {
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  auto *p = static_cast<uint16_t *>(ctx.contents(b));
  for (size_t i = 0; i < elems; ++i) {
    const float f = u(rng);
    if (dt == DType::kF16) {
      const _Float16 h = static_cast<_Float16>(f);
      std::memcpy(&p[i], &h, 2);
    } else {
      uint32_t x;
      std::memcpy(&x, &f, 4);
      p[i] = static_cast<uint16_t>(x >> 16);
    }
  }
}

bool run_case(MetalContext &ctx, DType dt, const KvPool &pool, const char *kind, int prompt, int kv_len, int runs,
              std::mt19937 &rng) {
  // One row: `prompt` query tokens at positions kv_len - prompt .. kv_len - 1.
  const int max_blocks = (kv_len + kBlock - 1) / kBlock;
  std::vector<int32_t> blocks(pool.num_blocks);
  std::iota(blocks.begin(), blocks.end(), 0);
  std::shuffle(blocks.begin(), blocks.end(), rng);
  blocks.resize(max_blocks);
  std::vector<int32_t> positions(prompt);
  std::iota(positions.begin(), positions.end(), kv_len - prompt);
  Buffer table = ints(ctx, blocks), qs = ints(ctx, {0, prompt}), pos = ints(ctx, positions);
  Buffer q = ctx.allocate(static_cast<size_t>(prompt) * kHeads * kHeadDim * 2);
  Buffer out = ctx.allocate(static_cast<size_t>(prompt) * kHeads * kHeadDim * 2);
  fill(ctx, q, static_cast<size_t>(prompt) * kHeads * kHeadDim, dt, rng);
  PagedBatch b;
  b.block_table = table;
  b.query_start = qs;
  b.positions = pos;
  b.rows = 1;
  b.max_blocks = max_blocks;
  b.tokens = prompt;
  b.max_seq_len = kv_len;
  b.decode_only = prompt == 1;

  std::string err;
  auto once = [&](int calls, double *secs) {
    auto s = ctx.new_stream();
    for (int i = 0; i < calls; ++i) {
      if (i) s->barrier();
      paged_attention(ctx, *s, dt, pool, 0, b, q, kHeads, out);
    }
    if (!s->wait(&err)) return false;
    *secs = s->gpu_seconds();
    return true;
  };
  // The first call compiles the pipelines: cold when the Metal shader cache does not hold them yet.
  const auto c0 = std::chrono::steady_clock::now();
  double t = 0;
  if (!once(1, &t)) {
    std::fprintf(stderr, "bench_attention: %s\n", err.c_str());
    return false;
  }
  const double first_call_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
  for (int i = 0; i < 5; ++i)
    if (!once(1, &t)) return false;
  std::vector<double> single, batched;
  for (int i = 0; i < runs; ++i) {
    if (!once(1, &t)) return false;
    single.push_back(t);
    if (!once(kLayersPerForward, &t)) return false;
    batched.push_back(t / kLayersPerForward);
  }
  const double med = median(single), med36 = median(batched);
  // Bytes of K and V the row reads, and attention FLOPs (QK^T and PV, causal).
  const double kv_bytes = 2.0 * kv_len * kKvHeads * kHeadDim * 2;
  double pairs = 0;
  for (int p : positions) pairs += p + 1;
  const double flops = 4.0 * pairs * kHeads * kHeadDim;
  std::printf(
      "{\"op\":\"paged_attention\",\"case\":\"%s\",\"dtype\":\"%s\",\"heads\":%d,\"kv_heads\":%d,\"head_dim\":%d,"
      "\"block_size\":%d,\"query_tokens\":%d,\"kv_len\":%d,\"runs\":%d,\"gpu_s_median\":%.9f,\"gpu_s_min\":%.9f,"
      "\"gpu_s_max\":%.9f,\"gpu_s_per_op_x36\":%.9f,\"kv_gb_per_s_x36\":%.2f,\"tflops_x36\":%.3f,"
      "\"first_call_wall_s\":%.4f}\n",
      kind, dt == DType::kBF16 ? "bf16" : "f16", kHeads, kKvHeads, kHeadDim, kBlock, prompt, kv_len, runs, med,
      *std::min_element(single.begin(), single.end()), *std::max_element(single.begin(), single.end()), med36,
      kv_bytes / med36 / 1e9, flops / med36 / 1e12, first_call_s);
  std::fflush(stdout);
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  const int runs = argc > 1 ? std::max(30, std::atoi(argv[1])) : 30;
  const DType dt = argc > 2 && std::string(argv[2]) == "f16" ? DType::kF16 : DType::kBF16;
  const std::string only = argc > 3 ? argv[3] : "all";
  std::string err;
  auto ctx = MetalContext::create(&err);
  if (!ctx) {
    std::fprintf(stderr, "bench_attention: %s\n", err.c_str());
    return 1;
  }
  std::mt19937 rng(42);
  KvPool pool;
  pool.layers = 1;
  pool.num_blocks = 320;  // > 4224 / 16 = 264 blocks
  pool.kv_heads = kKvHeads;
  pool.block_size = kBlock;
  pool.head_dim = kHeadDim;
  pool.dtype = dt;
  const size_t elems = 2ull * pool.num_blocks * kKvHeads * kBlock * kHeadDim;
  pool.base = ctx->allocate(elems * 2);
  if (!pool.base) {
    std::fprintf(stderr, "bench_attention: pool allocation failed\n");
    return 1;
  }
  fill(*ctx, pool.base, elems, dt, rng);
  bool ok = true;
  if (only != "prefill")
    for (int kv : {512, 1536, 4224}) ok = ok && run_case(*ctx, dt, pool, "decode", 1, kv, runs, rng);
  if (only != "decode")
    for (int n : {512, 4096}) ok = ok && run_case(*ctx, dt, pool, "prefill", n, n, runs, rng);
  return ok ? 0 : 1;
}
