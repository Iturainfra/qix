// rope, kv_write and paged_attention (ops.h) on Metal. The kernels are in shaders/attention.metal.
//
// paged_attention reads the paged pool in place. It runs up to three dispatches:
//  * paged_decode for rows with one query token (all rows when PagedBatch::decode_only). One threadgroup
//    per (split, kv head, row). It writes partial results to a scratch buffer.
//  * paged_decode_reduce merges the splits, after a barrier.
//  * paged_prefill for rows with two or more tokens (general batches only). It runs beside paged_decode:
//    the two write different rows of `out`.
//
// The split scratch is one buffer per MetalContext, reused by every call. A call starts with a
// barrier, so it never overwrites partials an earlier call in the same stream still reads. Streams on the
// queue are ordered by Metal's hazard tracking of the shared buffer.
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "csrc/metal/ops.h"

namespace tnd::metal {
namespace {
#include "csrc/metal/shaders/attention/params.h"

constexpr const char *kFile = "attention.metal";

// Splits of one row per kv head, from bench runs on an M4 Max (bf16, 2026-12-29, median of 15). 128 against 64:
// 4 query heads per kv head, KV 1536 / 4224: 17.1 / 32.0 us against 20.1 / 34.2; every other case is
// faster with 64 (KV 768: 11.7 against 13.8; 2 query heads, KV 4224: 29.3 against 31.6).
// Other chips are UNMEASURED.
int decode_splits(int group, int keys) { return group >= 4 && keys > 1024 ? 128 : 64; }
// With several rows the rows fill the GPU, so each gets fewer splits. UNMEASURED.
constexpr int kSplitTargetGroups = 1024;
constexpr int kSplitMinKeys = 4;
// 4 simdgroups against 8 at 2,048 tokens, KV 2048 / 4096: 1532 / 4724 us against 1573 / 4869 (same runs).
constexpr int kPrefillSimdgroups = 4;

const char *dtype_tag(DType dt, const char *what) {
  if (dt == DType::kF16) return "f16";
  if (dt == DType::kBF16) return "bf16";
  throw std::invalid_argument(std::string(what) + ": dtype must be f16 or bf16, got " +
                              std::to_string(static_cast<int>(dt)));
}

void require(bool ok, const std::string &what) {
  if (!ok) throw std::invalid_argument(what);
}

void require_aligned(const Buffer &b, const char *op, const char *name) {
  require(static_cast<bool>(b), std::string(op) + ": buffer " + name + " is empty");
  require(b.offset % 16 == 0, std::string(op) + ": buffer " + name + " offset " + std::to_string(b.offset) +
                                  " is not a multiple of 16 bytes");
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

// The pipeline of `fn` specialised with the simdgroup width (constant 0) the device reports.
Pipeline build(MetalContext &ctx, const std::string &fn, std::vector<FunctionConstant> constants) {
  const size_t sw = ctx.pipeline(kFile, "attention_simd_probe").simd_width;
  constants.push_back(FunctionConstant::Int(0, static_cast<int32_t>(sw)));
  Pipeline p = ctx.pipeline(kFile, fn, constants);
  if (p.simd_width != sw)
    throw std::runtime_error("metal " + fn + ": simd width " + std::to_string(p.simd_width) +
                             " differs from the probe's " + std::to_string(sw));
  return p;
}

// Per-context split scratch. The entry keeps a retain on the buffer and on the context's probe pipeline:
// a retained pipeline cannot be freed, so a new context never matches a dead context's entry even when
// it reuses the dead context's address.
struct Scratch {
  const void *probe = nullptr;
  void *buffer = nullptr;
  uint64_t bytes = 0;
};
std::mutex g_scratch_mu;
std::unordered_map<const MetalContext *, Scratch> g_scratch;

Buffer split_scratch(MetalContext &ctx, uint64_t bytes) {
  const void *probe = ctx.pipeline(kFile, "attention_simd_probe").handle;
  std::lock_guard<std::mutex> lk(g_scratch_mu);
  Scratch &e = g_scratch[&ctx];
  if (e.probe != probe) {
    if (e.buffer) CFRelease(e.buffer);
    if (e.probe) CFRelease(e.probe);
    e = Scratch{};
    CFRetain(probe);
    e.probe = probe;
  }
  if (e.bytes < bytes) {
    const uint64_t want = std::max(bytes, e.bytes * 2);
    Buffer b = ctx.allocate(want);
    if (!b) throw std::runtime_error("metal paged_attention: cannot allocate " + std::to_string(want) + " scratch bytes");
    CFRetain(b.handle);
    // The context and any command buffer still using the old buffer keep it alive.
    if (e.buffer) CFRelease(e.buffer);
    e.buffer = b.handle;
    e.bytes = want;
  }
  return Buffer{e.buffer, 0};
}

void check_pool(const KvPool &pool, int layer, const char *op) {
  dtype_tag(pool.dtype, op);
  require(pool.layers > 0 && pool.num_blocks > 0 && pool.kv_heads > 0 && pool.block_size > 0,
          std::string(op) + ": pool layers, num_blocks, kv_heads and block_size must be positive");
  require(layer >= 0 && layer < pool.layers,
          std::string(op) + ": layer " + std::to_string(layer) + " outside [0, " + std::to_string(pool.layers) + ")");
  require_aligned(pool.base, op, "pool.base");
}

// One layer's K plane; its V plane follows at +plane_bytes.
uint64_t plane_bytes(const KvPool &pool) {
  return static_cast<uint64_t>(pool.num_blocks) * pool.kv_heads * pool.block_size * pool.head_dim * 2;
}

}  // namespace

namespace {

// transformers: inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), all in float32.
std::vector<float> inverse_frequencies(float base, int head_dim) {
  std::vector<float> f(head_dim / 2);
  for (int i = 0; i < head_dim / 2; ++i)
    f[i] = 1.0f / std::pow(base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
  return f;
}

// Binds what both norm_rope kernels share and dispatches one simdgroup per (token, head). An empty weight
// and a partial rotation are function constants, so a full rotation with a norm has neither branch.
void encode_norm_rope(MetalContext &ctx, Stream &s, const std::string &name, DType dt, Buffer x, Buffer weight,
                      DType weight_dtype, Buffer angles, Buffer out, const NormRopeParams &prm) {
  require(prm.n >= 0 && prm.heads > 0, name + ": n " + std::to_string(prm.n) + ", heads " + std::to_string(prm.heads));
  require(prm.head_dim > 0 && prm.head_dim % 2 == 0 && prm.head_dim <= 2048,
          name + ": head_dim " + std::to_string(prm.head_dim) + " must be even and at most 2048");
  require(prm.pairs > 0 && prm.pairs <= prm.head_dim / 2,
          name + ": pairs " + std::to_string(prm.pairs) + " outside [1, head_dim / 2 = " +
              std::to_string(prm.head_dim / 2) + "]");
  require(x && angles && out, name + ": x, angles and out must be set");
  const bool norm = static_cast<bool>(weight);
  const char *tn = dtype_tag(dt, name.c_str());
  const char *w = !norm ? tn : weight_dtype == DType::kF32 ? "f32" : dtype_tag(weight_dtype, name.c_str());
  const Pipeline p = build(ctx, name + "_" + tn + "_" + w,
                           {FunctionConstant::Bool(5, norm), FunctionConstant::Bool(6, prm.pairs < prm.head_dim / 2)});
  s.set_pipeline(p);
  s.set_buffer(x, 0);
  if (norm) s.set_buffer(weight, 1);
  s.set_buffer(angles, 2);
  s.set_buffer(out, 4);
  s.set_bytes(&prm, sizeof prm, 5);
  const int per_group = std::max(1, std::min(prm.heads, static_cast<int>(p.max_threads / p.simd_width)));
  s.dispatch_threadgroups({static_cast<size_t>(ceil_div(prm.heads, per_group)), static_cast<size_t>(prm.n)},
                          {static_cast<size_t>(per_group) * p.simd_width});
}

}  // namespace

void rope_angles(MetalContext &ctx, Stream &s, Buffer positions, int n, Buffer inverse_frequencies, int pairs,
                 float scale, Buffer out) {
  require(n >= 0 && pairs > 0, "rope_angles: n " + std::to_string(n) + ", pairs " + std::to_string(pairs));
  require(std::isfinite(scale), "rope_angles: scale " + std::to_string(scale) + " must be finite");
  if (n == 0) return;
  require(positions && inverse_frequencies && out,
          "rope_angles: positions, inverse_frequencies and out must be set");
  const Pipeline p = build(ctx, "rope_angles", {});
  s.set_pipeline(p);
  s.set_buffer(positions, 0);
  s.set_buffer(inverse_frequencies, 1);
  s.set_buffer(out, 2);
  s.set_bytes(&scale, sizeof scale, 3);
  const size_t width = static_cast<size_t>(pairs);
  s.dispatch_threads({width, static_cast<size_t>(n)}, {std::min(p.max_threads, width)});
}

void norm_rope(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int heads, int head_dim, Buffer weight,
               DType weight_dtype, float eps, Buffer angles, int pairs, Buffer out) {
  if (n == 0) return;
  for (int i : {3, 6, 7}) s.set_buffer(x, i);  // unread by this form, but the slots must be bound
  encode_norm_rope(ctx, s, "norm_rope", dt, x, weight, weight_dtype, angles, out,
                   {n, heads, head_dim, eps, 0, 0, pairs});
}

void norm_rope_kv_write(MetalContext &ctx, Stream &s, const KvPool &pool, int layer, Buffer k, Buffer v, int n,
                        Buffer weight, DType weight_dtype, float eps, Buffer angles, int pairs, Buffer slots) {
  check_pool(pool, layer, "norm_rope_kv_write");
  if (n == 0) return;
  require(v && slots, "norm_rope_kv_write: v and slots must be set");
  const uint64_t plane = plane_bytes(pool);
  const Buffer kpl = pool.base.at(static_cast<uint64_t>(layer) * 2 * plane);
  s.set_buffer(v, 6);
  s.set_buffer(kpl.at(plane), 7);
  s.set_buffer(slots, 3);
  encode_norm_rope(ctx, s, "norm_rope_kv", pool.dtype, k, weight, weight_dtype, angles, kpl,
                   {n, pool.kv_heads, pool.head_dim, eps, pool.block_size, pool.num_blocks, pairs});
}

void rope(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int heads, int head_dim, Buffer positions,
          float base, Buffer out) {
  const char *tn = dtype_tag(dt, "rope");
  require(n >= 0, "rope: n " + std::to_string(n) + " is negative");
  require(heads > 0, "rope: heads " + std::to_string(heads) + " must be positive");
  require(head_dim > 0 && head_dim % 2 == 0, "rope: head_dim " + std::to_string(head_dim) + " must be even and positive");
  require(base > 0.0f && std::isfinite(base), "rope: base " + std::to_string(base) + " must be positive");
  // inv_freq goes in with set_bytes, which takes at most 4 KB.
  require(head_dim <= 2048, "rope: head_dim " + std::to_string(head_dim) + " is above 2048");
  if (n == 0) return;
  require(x && positions && out, "rope: x, positions and out must be set");
  const Pipeline p = build(ctx, std::string("rope_") + tn, {});
  const RopeParams prm{n, heads, head_dim, base};
  s.set_pipeline(p);
  s.set_buffer(x, 0);
  s.set_buffer(positions, 1);
  s.set_buffer(out, 2);
  s.set_bytes(&prm, sizeof prm, 3);
  const std::vector<float> inv_freq = inverse_frequencies(base, head_dim);
  s.set_bytes(inv_freq.data(), inv_freq.size() * sizeof(float), 4);
  const size_t half = static_cast<size_t>(head_dim / 2);
  const size_t tx = std::min(half, p.max_threads);
  const size_t ty = std::max<size_t>(1, std::min<size_t>(heads, p.max_threads / tx));
  s.dispatch_threads({half, static_cast<size_t>(heads), static_cast<size_t>(n)}, {tx, ty, 1});
}

void kv_write(MetalContext &ctx, Stream &s, const KvPool &pool, int layer, Buffer k, Buffer v, Buffer slots, int n) {
  check_pool(pool, layer, "kv_write");
  require(pool.head_dim > 0 && pool.head_dim % 8 == 0,
          "kv_write: head_dim " + std::to_string(pool.head_dim) + " must be a positive multiple of 8");
  require(n >= 0, "kv_write: n " + std::to_string(n) + " is negative");
  if (n == 0) return;
  require_aligned(k, "kv_write", "k");
  require_aligned(v, "kv_write", "v");
  require(static_cast<bool>(slots), "kv_write: slots must be set");
  const uint64_t plane = plane_bytes(pool);
  const Buffer kpl = pool.base.at(static_cast<uint64_t>(layer) * 2 * plane);
  const Pipeline p = build(ctx, "kv_write", {});
  const KvWriteParams prm{n, pool.kv_heads, pool.head_dim, pool.block_size, pool.num_blocks, 0, 0, 0};
  s.set_pipeline(p);
  s.set_buffer(k, 0);
  s.set_buffer(v, 1);
  s.set_buffer(slots, 2);
  s.set_buffer(kpl, 3);
  s.set_buffer(kpl.at(plane), 4);
  s.set_bytes(&prm, sizeof prm, 5);
  const size_t per_row = static_cast<size_t>(pool.head_dim / 8);
  const size_t tx = std::min(per_row, p.max_threads);
  const size_t ty = std::max<size_t>(1, std::min<size_t>(pool.kv_heads, p.max_threads / tx));
  s.dispatch_threads({per_row, static_cast<size_t>(pool.kv_heads), static_cast<size_t>(n)}, {tx, ty, 1});
}

void paged_attention(MetalContext &ctx, Stream &s, DType dt, const KvPool &pool, int layer, const PagedBatch &b,
                     Buffer q, int heads, Buffer out) {
  const char *tn = dtype_tag(dt, "paged_attention");
  check_pool(pool, layer, "paged_attention");
  require(pool.dtype == dt, "paged_attention: pool dtype differs from the activation dtype");
  const int D = pool.head_dim;
  require(D == 64 || D == 128 || D == 256,
          "paged_attention: head_dim " + std::to_string(D) + " is not 64, 128 or 256");
  require(b.window >= 0, "paged_attention: window " + std::to_string(b.window) + " is negative");
  int sink_type = 0;  // the shader's kSinkType: 0 = no sinks
  if (b.sinks) {
    require(b.sinks_dtype == DType::kF16 || b.sinks_dtype == DType::kBF16 || b.sinks_dtype == DType::kF32,
            "paged_attention: sinks_dtype must be f16, bf16 or f32, got " +
                std::to_string(static_cast<int>(b.sinks_dtype)));
    sink_type = b.sinks_dtype == DType::kF16 ? 1 : b.sinks_dtype == DType::kBF16 ? 2 : 3;
  }
  require(heads > 0 && heads % pool.kv_heads == 0,
          "paged_attention: heads " + std::to_string(heads) + " is not a positive multiple of kv_heads " +
              std::to_string(pool.kv_heads));
  const int G = heads / pool.kv_heads;
  require(pool.block_size % 16 == 0,  // a key tile (16) and a decode step (4) each sit in one block
          "paged_attention: block_size " + std::to_string(pool.block_size) + " is not a multiple of 16");
  require(G <= 8, "paged_attention: heads / kv_heads = " + std::to_string(G) + " is above 8");
  require(b.rows >= 0 && b.tokens >= 0, "paged_attention: rows and tokens must not be negative");
  if (b.rows == 0 || b.tokens == 0) return;
  require(b.max_blocks > 0, "paged_attention: max_blocks " + std::to_string(b.max_blocks) + " must be positive");
  require(!b.decode_only || b.tokens == b.rows,
          "paged_attention: decode_only with " + std::to_string(b.tokens) + " tokens for " + std::to_string(b.rows) +
              " rows");
  require(b.block_table && b.query_start && b.positions, "paged_attention: block_table, query_start and positions must be set");
  require_aligned(q, "paged_attention", "q");
  require_aligned(out, "paged_attention", "out");
  require(static_cast<int64_t>(b.max_blocks) * pool.block_size <= INT32_MAX,
          "paged_attention: max_blocks * block_size overflows int32");

  const uint64_t plane = plane_bytes(pool);
  const Buffer kpl = pool.base.at(static_cast<uint64_t>(layer) * 2 * plane);
  const Buffer vpl = kpl.at(plane);
  const bool general = !b.decode_only;
  const std::string sfx = std::string(tn) + "_" + std::to_string(D);

  // Splits: enough decode threadgroups to fill the GPU, and a few keys each at least. A window bounds the
  // keys a row reads.
  int max_seq = std::max(1, std::min(b.max_seq_len, b.max_blocks * pool.block_size));
  if (b.window > 0) max_seq = std::min(max_seq, b.window);
  const int groups = b.rows * pool.kv_heads;
  const int splits = std::max(1, std::min({decode_splits(G, max_seq), ceil_div(max_seq, kSplitMinKeys), ceil_div(kSplitTargetGroups, groups)}));

  AttnParams prm{};
  prm.rows = b.rows;
  prm.max_blocks = b.max_blocks;
  prm.tokens = b.tokens;
  prm.heads = heads;
  prm.kv_heads = pool.kv_heads;
  prm.block_size = pool.block_size;
  prm.num_blocks = pool.num_blocks;
  prm.splits = splits;
  prm.tile_tokens = kPrefillSimdgroups * 8 / G;
  prm.scale_log2 = static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(D)));
  prm.window = b.window;

  const std::vector<FunctionConstant> consts = {FunctionConstant::Int(1, G), FunctionConstant::Bool(2, general),
                                                FunctionConstant::Int(4, pool.block_size),
                                                FunctionConstant::Bool(7, b.window > 0),
                                                FunctionConstant::Int(8, sink_type)};
  const uint64_t n_part = static_cast<uint64_t>(b.rows) * heads * splits;
  const uint64_t o_bytes = n_part * D * sizeof(float);
  const Buffer part_o = split_scratch(ctx, o_bytes + n_part * 2 * sizeof(float));
  const Buffer part_ml = part_o.at(o_bytes);
  s.barrier();

  const Pipeline dec = build(ctx, "paged_decode_" + sfx, consts);
  if (dec.simd_width != 32)
    throw std::runtime_error("metal paged_decode: needs 32-lane simdgroups, the device has " +
                             std::to_string(dec.simd_width));
  s.set_pipeline(dec);
  s.set_buffer(q, 0);
  s.set_buffer(kpl, 1);
  s.set_buffer(vpl, 2);
  s.set_buffer(b.block_table, 3);
  s.set_buffer(b.query_start, 4);
  s.set_buffer(b.positions, 5);
  s.set_buffer(part_o, 7);
  s.set_buffer(part_ml, 8);
  s.set_bytes(&prm, sizeof prm, 9);
  s.dispatch_threadgroups({static_cast<size_t>(splits), static_cast<size_t>(pool.kv_heads), static_cast<size_t>(b.rows)},
                          {static_cast<size_t>(G) * 32});

  if (general) {
    const Pipeline pre = build(ctx, "paged_prefill_" + sfx, consts);
    if (pre.simd_width != 32)
      throw std::runtime_error("metal paged_prefill: needs 32-lane simdgroups, the device has " +
                               std::to_string(pre.simd_width));
    // Every row with >= 2 tokens adds at most one partial tile.
    const int tiles = ceil_div(b.tokens, prm.tile_tokens) + b.rows;
    s.set_pipeline(pre);
    s.set_buffer(q, 0);
    s.set_buffer(kpl, 1);
    s.set_buffer(vpl, 2);
    s.set_buffer(b.block_table, 3);
    s.set_buffer(b.query_start, 4);
    s.set_buffer(b.positions, 5);
    s.set_buffer(out, 6);
    s.set_bytes(&prm, sizeof prm, 9);
    if (b.sinks) s.set_buffer(b.sinks, 10);
    s.dispatch_threadgroups({static_cast<size_t>(tiles), static_cast<size_t>(pool.kv_heads), 1},
                            {static_cast<size_t>(kPrefillSimdgroups) * 32, 1, 1});
  }

  s.barrier();
  const Pipeline red = build(ctx, "paged_decode_reduce_" + sfx, consts);
  s.set_pipeline(red);
  s.set_buffer(part_o, 0);
  s.set_buffer(part_ml, 1);
  s.set_buffer(b.query_start, 2);
  s.set_buffer(out, 3);
  s.set_bytes(&prm, sizeof prm, 4);
  if (b.sinks) s.set_buffer(b.sinks, 5);
  s.dispatch_threadgroups({static_cast<size_t>(heads), static_cast<size_t>(b.rows)},
                          {std::min<size_t>(red.max_threads / 32, D / 4) * 32});
}

}  // namespace tnd::metal
