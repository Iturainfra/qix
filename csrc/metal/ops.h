#pragma once
// The operations a transformer forward needs, one function per operation. Each one ENCODES into
// `s` and returns; nothing runs until the stream is committed.
//
// Rules every op follows:
//  * Tensors are dense and row-major. A shape is written slowest dimension first.
//  * `dt` is the activation type: kF16 or kBF16. Reductions accumulate in float.
//  * The caller puts s.barrier() between ops that depend on each other. An op that issues several
//    dependent dispatches puts the barriers between its own dispatches.
//  * Inputs and outputs do not alias, unless the op says so.
//  * A shape or type an op cannot run throws std::invalid_argument naming the value. It never
//    falls back silently.
#include "csrc/metal/metal_context.h"

namespace tnd::metal {

enum class QuantMode { kAffine, kMxfp4 };

// An MLX affine-quantized matrix [rows, cols]: value = scale * q + bias, q unsigned, packed low
// bits first into uint32, one scale and one bias per `group_size` columns of a row. `mode` kMxfp4
// is the other storage: see the field.
struct QuantMatrix {
  Buffer weight;  // uint32 [rows, cols * bits / 32]
  Buffer scales;  // `scale_dtype` [rows, cols / group_size]
  Buffer biases;  // same shape and type as scales
  int rows = 0;
  int cols = 0;
  int bits = 0;        // 4 or 8
  int group_size = 0;  // 32, 64 or 128
  DType scale_dtype = DType::kBF16;
  QuantMode mode = QuantMode::kAffine;  // kMxfp4: bits 4, group_size 32, scales are one uint8 exponent per group, biases empty
  Buffer bias;                          // additive bias [rows]; empty = none
  DType bias_dtype = DType::kBF16;
};

// quantized_matmul.cpp: out[m, rows] = x[m, cols] * W^T, plus w.bias on every row of out when it is set.
// Both storage modes. The bias is a second dispatch after a barrier, rounded to `dt` as a separate add would.
void quantized_matmul(MetalContext &ctx, Stream &s, DType dt, Buffer x, int m, const QuantMatrix &w, Buffer out);

// tensor_ops.cpp
// out[n, w.cols] = dequantized row ids[i] of w. ids: int32 [n].
void quantized_embedding(MetalContext &ctx, Stream &s, DType dt, Buffer ids, int n, const QuantMatrix &w, Buffer out);
// out[n, dim] = x / sqrt(mean(x^2) + eps) * weight. weight: `weight_dtype` [dim]. q/k norm is n = tokens * heads.
void rms_norm(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int dim, Buffer weight, DType weight_dtype,
              float eps, Buffer out);
// h += delta, then out = rms_norm(h). One dispatch for what add and rms_norm do in two.
void add_rms_norm(MetalContext &ctx, Stream &s, DType dt, Buffer h, Buffer delta, int n, int dim, Buffer weight,
                  DType weight_dtype, float eps, Buffer out);
// out[i] = a[i] + b[i]. out may be a or b.
void add(MetalContext &ctx, Stream &s, DType dt, Buffer a, Buffer b, size_t count, Buffer out);
// out[i] = silu(gate[i]) * up[i]. out may be gate or up.
void silu_mul(MetalContext &ctx, Stream &s, DType dt, Buffer gate, Buffer up, size_t count, Buffer out);
// out[i] = x[i] * sigmoid(gate[i]). out may be x or gate.
void sigmoid_gate(MetalContext &ctx, Stream &s, DType dt, Buffer x, Buffer gate, size_t count, Buffer out);
// out[i, :] = x[rows[i], :]. rows: int32 [n].
void gather_rows(MetalContext &ctx, Stream &s, DType dt, Buffer x, int dim, Buffer rows, int n, Buffer out);

// attention.cpp
// The paged KV pool, the layout python/tnd/kv_cache.py uses:
// [layers, 2 (0 = K, 1 = V), num_blocks, kv_heads, block_size, head_dim].
struct KvPool {
  Buffer base;
  int layers = 0;
  int num_blocks = 0;
  int kv_heads = 0;
  int block_size = 0;
  int head_dim = 0;
  DType dtype = DType::kBF16;
};
// Rotates x [n, heads, head_dim] by positions int32 [n]. The convention is MLX's traditional=false:
// dimension i pairs with i + head_dim / 2, frequency base^(-2i / head_dim).
void rope(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int heads, int head_dim, Buffer positions,
          float base, Buffer out);
// out: float [n, pairs, 2], the cos and sin of positions[t] * inverse_frequencies[i], each times `scale`.
// inverse_frequencies: float [pairs], so every rotation variant is data. norm_rope reads `out`, so a step
// computes it once.
void rope_angles(MetalContext &ctx, Stream &s, Buffer positions, int n, Buffer inverse_frequencies, int pairs,
                 float scale, Buffer out);
// out = rope(rms_norm(x)) for x [n, heads, head_dim]: a query, in one dispatch. An empty `weight` means no
// norm, only the rotation (weight_dtype and eps are then unused). The first 2 * pairs dimensions rotate,
// dimension i with i + pairs, and the rest pass through. pairs = head_dim / 2 rotates everything.
// `angles` comes from rope_angles with the same `pairs`.
void norm_rope(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, int heads, int head_dim, Buffer weight,
               DType weight_dtype, float eps, Buffer angles, int pairs, Buffer out);
// kv_write(rope(rms_norm(k)), v) in one dispatch, with norm_rope's rules for `weight` and `pairs`.
void norm_rope_kv_write(MetalContext &ctx, Stream &s, const KvPool &pool, int layer, Buffer k, Buffer v, int n,
                        Buffer weight, DType weight_dtype, float eps, Buffer angles, int pairs, Buffer slots);
// Writes k and v [n, kv_heads, head_dim] to slots int32 [n]. slot = block * block_size + offset; a slot < 0 is skipped.
void kv_write(MetalContext &ctx, Stream &s, const KvPool &pool, int layer, Buffer k, Buffer v, Buffer slots, int n);
// Causal attention over the paged pool, for prefill, chunked prefill and decode rows in one batch.
// Token t of row r (query_start[r] <= t < query_start[r+1]) stands at positions[t] and reads the row's
// KV at positions 0 .. positions[t], whose blocks are block_table[r * max_blocks + p / block_size].
struct PagedBatch {
  Buffer block_table;  // int32 [rows, max_blocks]
  Buffer query_start;  // int32 [rows + 1]
  Buffer positions;    // int32 [tokens]
  int rows = 0;
  int max_blocks = 0;
  int tokens = 0;
  int max_seq_len = 0;     // the largest positions[t] + 1
  bool decode_only = false;  // every row holds one token
  int window = 0;            // 0 = causal; w = position p reads only positions p - w + 1 .. p
  Buffer sinks;              // `sinks_dtype` [heads]: one more logit per query head, added as is to the softmax's denominator (its value is zero); empty = none
  DType sinks_dtype = DType::kBF16;  // kF16, kBF16 or kF32
};
// q, out: [tokens, heads, head_dim]. head_dim is 64, 128 or 256. heads is 1 to 8 times pool.kv_heads. Scale is
// 1 / sqrt(head_dim). With a window, a block that no query of a row can see is not read, so it may be freed.
void paged_attention(MetalContext &ctx, Stream &s, DType dt, const KvPool &pool, int layer, const PagedBatch &b,
                     Buffer q, int heads, Buffer out);

// sampling.cpp
// ids[t] = source[t] < 0 ? ids[t] : last_token[source[t]]. For rows whose input token is still in flight
// (AssembledBatch::row_token_in_flight). ids, source: int32 [n]. In place.
void resolve_in_flight_tokens(MetalContext &ctx, Stream &s, Buffer ids, Buffer source, int n, Buffer last_token);
// One row's sampling settings, as the shader reads them. temperature 0 is greedy.
struct alignas(16) SampleRow {
  float temperature = 0;
  float top_p = 1;
  float min_p = 0;
  int32_t top_k = 0;  // 0 = off
  uint32_t seed_lo = 0, seed_hi = 0;
  uint32_t step = 0;           // the row's output position: the noise counter
  int32_t store_slot = -1;     // where last_token gets this row's token; -1 = nowhere
};
static_assert(sizeof(SampleRow) == 32);
// tokens int32 [n] = one token per logits row [n, vocab]. Greedy ties go to the lowest id. `mask` is
// optional: uint32 [n, (vocab + 31) / 32], bit 1 = allowed. Also writes last_token[store_slot].
void sample(MetalContext &ctx, Stream &s, DType dt, Buffer logits, int n, int vocab, Buffer rows /* SampleRow [n] */,
            Buffer mask, Buffer tokens, Buffer last_token);
// sample() for rows that are all greedy and have no mask, spread over the whole GPU: tokens[i] and
// last_token[store + i] get the first largest logit of row i, NaN skipped. scratch: argmax_scratch_bytes(n).
size_t argmax_scratch_bytes(int n);
void sample_greedy(MetalContext &ctx, Stream &s, DType dt, Buffer logits, int n, int vocab, int store, Buffer scratch,
                   Buffer tokens, Buffer last_token);

}  // namespace tnd::metal
