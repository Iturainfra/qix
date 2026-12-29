// bench_quantized_matmul: GPU time of quantized_matmul on the Qwen3-8B 4-bit shapes (bf16, group 64).
//
// One JSON line per (shape, m). A run is one stream of `dispatches` products separated by barriers, as
// a forward's dependent matmuls are. Each product reads a different copy of W from a pool of at least
// 1.25 GB, so at m = 1 the figure is DRAM bandwidth, not the system cache. The time per product is the
// run's GPU time over `dispatches`; the line gives the median, p10 and p90 over `runs` runs after warmup.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

constexpr uint64_t kPoolBytes = uint64_t(1536) << 20;  // above the 1 GB floor and any SoC cache
constexpr uint64_t kAlign = 256;
constexpr int kWarmup = 5;
constexpr int kRuns = 50;

uint64_t align_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct Shape {
  const char *name;
  int cols, rows;
};

struct Layout {
  uint64_t weight_bytes, scale_bytes, copy_bytes;
  int copies;
};

Layout layout(const Shape &sh, int bits, int group) {
  Layout l;
  l.weight_bytes = uint64_t(sh.rows) * sh.cols * bits / 8;
  l.scale_bytes = uint64_t(sh.rows) * (sh.cols / group) * 2;
  l.copy_bytes = align_up(l.weight_bytes) + 2 * align_up(l.scale_bytes);
  l.copies = static_cast<int>(kPoolBytes / l.copy_bytes);
  return l;
}

QuantMatrix copy_at(Buffer pool, const Layout &l, const Shape &sh, int bits, int group, int i) {
  QuantMatrix w;
  const uint64_t base = uint64_t(i) * l.copy_bytes;
  w.weight = pool.at(base);
  w.scales = pool.at(base + align_up(l.weight_bytes));
  w.biases = pool.at(base + align_up(l.weight_bytes) + align_up(l.scale_bytes));
  w.rows = sh.rows;
  w.cols = sh.cols;
  w.bits = bits;
  w.group_size = group;
  w.scale_dtype = DType::kBF16;
  return w;
}

struct Stats {
  double median, p10, p90;
};

Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[static_cast<size_t>(q * (v.size() - 1) + 0.5)]; };
  return {at(0.5), at(0.1), at(0.9)};
}

// Encodes `dispatches` products into one stream and returns the GPU seconds per product.
template <typename Encode>
double time_run(MetalContext &ctx, int dispatches, Encode encode) {
  auto s = ctx.new_stream();
  for (int i = 0; i < dispatches; ++i) {
    encode(*s, i);
    s->barrier();
  }
  std::string err;
  if (!s->wait(&err)) throw std::runtime_error("command buffer failed: " + err);
  return s->gpu_seconds() / dispatches;
}

template <typename Encode>
std::vector<double> sample(MetalContext &ctx, int dispatches, int runs, Encode encode) {
  for (int i = 0; i < kWarmup; ++i) time_run(ctx, dispatches, encode);
  std::vector<double> t;
  for (int i = 0; i < runs; ++i) t.push_back(time_run(ctx, dispatches, encode));
  return t;
}

void fill(MetalContext &ctx, Buffer b, uint64_t bytes) {
  // 16-bit values below 0x4000: finite as bf16 (below 2.0), arbitrary as packed weights.
  auto *p = static_cast<uint16_t *>(ctx.contents(b));
  uint64_t state = 0x9e3779b97f4a7c15ull;
  for (uint64_t i = 0; i < bytes / 2; ++i) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    p[i] = static_cast<uint16_t>(state >> 48) & 0x3fff;
  }
}

const Shape kShapes[] = {
    {"q_proj", 4096, 4096},  {"k_proj", 4096, 1024},  {"v_proj", 4096, 1024},       {"o_proj", 4096, 4096},
    {"gate_proj", 4096, 12288}, {"up_proj", 4096, 12288}, {"down_proj", 12288, 4096}, {"lm_head", 4096, 151936},
};

}  // namespace

int main() {
  std::string err;
  auto ctx = MetalContext::create(&err);
  if (!ctx) {
    std::fprintf(stderr, "bench_quantized_matmul: %s\n", err.c_str());
    return 1;
  }
  const int bits = 4, group = 64;
  const DType dt = DType::kBF16;
  Buffer pool = ctx->allocate(kPoolBytes);
  Buffer x = ctx->allocate(uint64_t(512) * 12288 * 2);
  Buffer out = ctx->allocate(uint64_t(512) * 151936 * 2);
  if (!pool || !x || !out) {
    std::fprintf(stderr, "bench_quantized_matmul: allocation refused\n");
    return 1;
  }
  fill(*ctx, pool, kPoolBytes);
  fill(*ctx, x, uint64_t(512) * 12288 * 2);
  const DeviceInfo &info = ctx->info();

  try {
    {
      // Compile the shader file once, outside every timed run, and report how long it took.
      const auto t0 = std::chrono::steady_clock::now();
      const Shape &sh = kShapes[0];
      const Layout l = layout(sh, bits, group);
      time_run(*ctx, 1, [&](Stream &s, int) { quantized_matmul(*ctx, s, dt, x, 1, copy_at(pool, l, sh, bits, group, 0), out); });
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("{\"device\":\"%s\",\"architecture\":\"%s\",\"pool_bytes\":%llu,\"first_call_ms\":%.1f}\n",
                  info.name.c_str(), info.architecture.c_str(), static_cast<unsigned long long>(kPoolBytes), ms);
    }

    for (const Shape &sh : kShapes) {
      const Layout l = layout(sh, bits, group);
      for (int m : {1, 512}) {
        // m = 1 reads every copy once per run. m = 512 is compute-bound: 8 products per run is enough.
        const int dispatches = m == 1 ? l.copies : std::min(l.copies, 8);
        const auto t = sample(*ctx, dispatches, kRuns, [&](Stream &s, int i) {
          quantized_matmul(*ctx, s, dt, x, m, copy_at(pool, l, sh, bits, group, i % l.copies), out);
        });
        const Stats st = stats(t);
        const double bytes = double(l.weight_bytes + 2 * l.scale_bytes);
        const double flops = 2.0 * m * sh.rows * sh.cols;
        std::printf("{\"shape\":\"%s\",\"cols\":%d,\"rows\":%d,\"m\":%d,\"dtype\":\"bf16\",\"bits\":%d,\"group\":%d,"
                    "\"copies\":%d,\"dispatches_per_run\":%d,\"runs\":%d,\"median_s\":%.4e,\"p10_s\":%.4e,"
                    "\"p90_s\":%.4e,\"weight_gbps\":%.1f,\"tflops\":%.2f}\n",
                    sh.name, sh.cols, sh.rows, m, bits, group, l.copies, dispatches, kRuns, st.median, st.p10,
                    st.p90, bytes / st.median / 1e9, flops / st.median / 1e12);
        std::fflush(stdout);
      }
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "bench_quantized_matmul: %s\n", e.what());
    return 1;
  }
  return 0;
}
