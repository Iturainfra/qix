// RoPE, the KV write and paged attention for csrc/metal/attention.cpp.
//
// The paged KV pool is [layers, 2, num_blocks, kv_heads, block_size, head_dim] (python/tnd/kv_cache.py).
// The host binds one layer's K plane and V plane as separate buffers, so a key at position p of row r is
//   plane[((block_table[r][p / block_size] * kv_heads + kv_head) * block_size + p % block_size) * head_dim + d].
// Every kernel reads the pool in place: nothing is copied into a contiguous cache.
//
// Query head hq reads kv head hq / group (group = heads / kv_heads), as in Hugging Face repeat_kv.
// Scores are kept in base 2: q is scaled by log2(e) / sqrt(head_dim) and softmax uses exp2.
// A masked score never enters exp2: its probability is set to 0, so no infinity is needed under fast math.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#include "attention/params.h"

// Function constants. The host passes the pipeline's threadExecutionWidth as kSimd.
constant int kSimdIn [[function_constant(0)]];
constant int kSimd = is_function_constant_defined(kSimdIn) ? kSimdIn : 32;
constant int kGroupIn [[function_constant(1)]];
constant int kGroup = is_function_constant_defined(kGroupIn) ? kGroupIn : 1;
// General batch: the decode kernels take only rows with one query token; the prefill kernel takes the rest.
constant bool kGeneralIn [[function_constant(2)]];
constant bool kGeneral = is_function_constant_defined(kGeneralIn) && kGeneralIn;

// Tokens per block. A constant, so that a power of two divides with a shift: two divisions per key by a
// run-time value were over a third of paged_decode.
constant int kBlock [[function_constant(4)]];
// norm_rope. kNorm false: no weight, only the rotation. kPartial: fewer than head_dim / 2 pairs rotate.
constant bool kNormIn [[function_constant(5)]];
constant bool kNorm = !is_function_constant_defined(kNormIn) || kNormIn;
constant bool kPartialIn [[function_constant(6)]];
constant bool kPartial = is_function_constant_defined(kPartialIn) && kPartialIn;
// paged_attention with a sliding window.
constant bool kWindowedIn [[function_constant(7)]];
constant bool kWindowed = is_function_constant_defined(kWindowedIn) && kWindowedIn;
// paged_attention with a sink logit per query head: 0 = none, else its type, 1 half, 2 bfloat, 3 float.
constant int kSinkTypeIn [[function_constant(8)]];
constant int kSinkType = is_function_constant_defined(kSinkTypeIn) ? kSinkTypeIn : 0;
constant bool kSink = kSinkType != 0;

constant constexpr float kNegBig = -1.0e30f;

#define instantiate_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

// Reads the simdgroup width of this library's pipelines.
[[kernel]] void attention_simd_probe(device int *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 0; }

// The sink of query head hq in base 2, like the scores. The sink is a logit beside the scaled scores (it is
// not multiplied by 1 / sqrt(head_dim)), and its value vector is zero, so it only grows the denominator.
inline float sink_log2(device const uchar *sinks, int hq) {
  const float x = kSinkType == 1   ? float(((device const half *)sinks)[hq])
                  : kSinkType == 2 ? float(((device const bfloat *)sinks)[hq])
                                   : ((device const float *)sinks)[hq];
  return x * M_LOG2E_F;
}

// ---------------------------------------------------------------------------------------------------
// RoPE, MLX traditional=false: dimension i pairs with i + head_dim / 2.
// inv_freq [head_dim / 2] comes from the host, computed in float as Hugging Face does: at position 4e4 one
// ulp of inv_freq moves theta by about 2e-3 radians, so a device pow with another rounding would not match.
// theta = position * inv_freq in float; precise trig, because theta reaches 1e4 radians and more.
template <typename T>
[[kernel]] void rope(device const T *x [[buffer(0)]], device const int *positions [[buffer(1)]],
                     device T *out [[buffer(2)]], constant RopeParams &p [[buffer(3)]],
                     constant float *inv_freq [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const int half_d = p.head_dim / 2;
  const int i = gid.x, h = gid.y, t = gid.z;
  if (i >= half_d || h >= p.heads || t >= p.n) return;
  const float theta = float(positions[t]) * inv_freq[i];
  const float c = precise::cos(theta), s = precise::sin(theta);
  const ulong row = (ulong(t) * ulong(p.heads) + ulong(h)) * ulong(p.head_dim);
  const float a = float(x[row + i]), b = float(x[row + i + half_d]);
  out[row + i] = T(a * c - b * s);
  out[row + i + half_d] = T(b * c + a * s);
}
instantiate_kernel("rope_f16", rope, half)
instantiate_kernel("rope_bf16", rope, bfloat)

// ---------------------------------------------------------------------------------------------------
// KV write: one thread copies 16 bytes (8 elements of a 2-byte type) of K and of V for one token and head.
[[kernel]] void kv_write(device const uint4 *k [[buffer(0)]], device const uint4 *v [[buffer(1)]],
                         device const int *slots [[buffer(2)]], device uint4 *kp [[buffer(3)]],
                         device uint4 *vp [[buffer(4)]], constant KvWriteParams &p [[buffer(5)]],
                         uint3 gid [[thread_position_in_grid]]) {
  const int per_row = p.head_dim / 8;
  const int c = gid.x, h = gid.y, t = gid.z;
  if (c >= per_row || h >= p.kv_heads || t >= p.n) return;
  const long slot = slots[t];
  if (slot < 0 || slot >= long(p.num_blocks) * long(p.block_size)) return;
  const ulong blk = ulong(slot) / ulong(p.block_size), off = ulong(slot) % ulong(p.block_size);
  const ulong src = (ulong(t) * ulong(p.kv_heads) + ulong(h)) * ulong(per_row) + ulong(c);
  const ulong dst = ((blk * ulong(p.kv_heads) + ulong(h)) * ulong(p.block_size) + off) * ulong(per_row) + ulong(c);
  kp[dst] = k[src];
  vp[dst] = v[src];
}

// ---------------------------------------------------------------------------------------------------
// cos and sin of every (token, pair), times `scale`, once per step: every layer and head reads the same angles.
[[kernel]] void rope_angles(device const int *positions [[buffer(0)]], device const float *inv_freq [[buffer(1)]],
                            device float2 *out [[buffer(2)]], constant float &scale [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const float theta = float(positions[gid.y]) * inv_freq[gid.x];
  out[ulong(gid.y) * grid.x + gid.x] = float2(precise::cos(theta), precise::sin(theta)) * scale;
}

// RMS norm, then RoPE, of one head per simdgroup; both follow the separate kernels, rounding to T
// between them. kCache writes the result to the token's slot of the K plane, and v to the V plane.
// Three dependent dispatches (norm, rope, kv_write) become one, so a layer has two barriers fewer.
template <typename T, typename W, bool kCache>
[[kernel]] void norm_rope(device const T *x [[buffer(0)]], device const W *weight [[buffer(1), function_constant(kNorm)]],
                          device const float2 *angles [[buffer(2)]], device const int *slots [[buffer(3)]],
                          device T *out [[buffer(4)]], constant NormRopeParams &p [[buffer(5)]],
                          device const T *v [[buffer(6)]], device T *vp [[buffer(7)]],
                          uint3 tgp [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
  const int h = int(tgp.x * nsg + sg), t = tgp.y, half_d = kPartial ? p.pairs : p.head_dim / 2;
  if (h >= p.heads) return;
  const ulong src = (ulong(t) * ulong(p.heads) + ulong(h)) * ulong(p.head_dim);
  ulong dst = src;
  if (kCache) {
    const long slot = slots[t];
    if (slot < 0 || slot >= long(p.num_blocks) * long(p.block_size)) return;
    const ulong blk = ulong(slot) / ulong(p.block_size), off = ulong(slot) % ulong(p.block_size);
    dst = ((blk * ulong(p.heads) + ulong(h)) * ulong(p.block_size) + off) * ulong(p.head_dim);
  }
  float sq = 0.0f;
  if (kNorm) {
    for (int i = lane; i < p.head_dim; i += lanes) {
      const float e = float(x[src + i]);
      sq += e * e;
    }
  }
  const float scale = kNorm ? rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps) : 1.0f;
  for (int i = lane; i < half_d; i += lanes) {
    const float a = kNorm ? float(T(float(x[src + i]) * scale * float(weight[i]))) : float(x[src + i]);
    const float b = kNorm ? float(T(float(x[src + i + half_d]) * scale * float(weight[i + half_d]))) : float(x[src + i + half_d]);
    const float c = angles[ulong(t) * half_d + i].x, s = angles[ulong(t) * half_d + i].y;
    out[dst + i] = T(a * c - b * s);
    out[dst + i + half_d] = T(b * c + a * s);
    if (kCache) {
      vp[dst + i] = v[src + i];
      vp[dst + i + half_d] = v[src + i + half_d];
    }
  }
  if (kPartial) {  // the dimensions past the rotated pairs: normed, not rotated
    for (int i = 2 * half_d + lane; i < p.head_dim; i += lanes) {
      T e = x[src + i];
      if (kNorm) e = T(float(e) * scale * float(weight[i]));
      out[dst + i] = e;
      if (kCache) vp[dst + i] = v[src + i];
    }
  }
}
#define NORM_ROPE(T, TS, W, WS)                                          \
  instantiate_kernel("norm_rope_" TS "_" WS, norm_rope, T, W, false)     \
  instantiate_kernel("norm_rope_kv_" TS "_" WS, norm_rope, T, W, true)
NORM_ROPE(half, "f16", half, "f16")
NORM_ROPE(half, "f16", bfloat, "bf16")
NORM_ROPE(half, "f16", float, "f32")
NORM_ROPE(bfloat, "bf16", half, "f16")
NORM_ROPE(bfloat, "bf16", bfloat, "bf16")
NORM_ROPE(bfloat, "bf16", float, "f32")

// ---------------------------------------------------------------------------------------------------
// Decode: one query token per row, in two dispatches. The structure is MLX's sdpa_vector_2pass
// (mlx/backend/metal/kernels/sdpa_vector.h, v0.33.0, MIT, see shaders/mlx/LICENSE) over a paged pool.
//
// First pass: threadgroup = (split, kv head, row), one simdgroup per query head of the kv head. A
// simdgroup walks keys split, split + splits, ... with an online softmax. A key's K and V are read by the
// 32 lanes, D / 32 elements each (two loads of 4 when D is 256), and nothing goes through threadgroup
// memory. The loads of kAhead keys are issued together so that the hardware overlaps them.
// With a window the walk starts at the kAhead step that holds the oldest key in the window.
template <typename T, int D>
[[kernel]] void paged_decode(device const T *q [[buffer(0)]], device const T *kp [[buffer(1)]],
                             device const T *vp [[buffer(2)]], device const int *block_table [[buffer(3)]],
                             device const int *query_start [[buffer(4)]], device const int *positions [[buffer(5)]],
                             device float *part_o [[buffer(7)]], device float2 *part_ml [[buffer(8)]],
                             constant AttnParams &p [[buffer(9)]], uint3 tgp [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr int E = D > 128 ? 4 : D / 32;  // elements of one load; a vector holds at most 4
  constexpr int N = D / (32 * E);          // loads a lane makes per head
  constexpr int kAhead = 4;
  using vecE = vec<T, E>;
  using floatE = vec<float, E>;
  const int split = tgp.x, h = tgp.y, r = tgp.z, g = sg;
  const int t = query_start[r];
  if (kGeneral && query_start[r + 1] - t != 1) return;
  const int kv_len = min(positions[t] + 1, p.max_blocks * kBlock);
  const int hq = h * kGroup + g;
  device const T *qrow = q + (ulong(t) * ulong(p.heads) + ulong(hq)) * D + lane * E;
  floatE qv[N];
  #pragma clang loop unroll(full)
  for (int n = 0; n < N; ++n) qv[n] = floatE(*(device const vecE *)(qrow + n * 32 * E)) * p.scale_log2;
  device const int *bt = block_table + ulong(r) * ulong(p.max_blocks);
  const ulong head_off = ulong(h) * ulong(kBlock) * D + lane * E;
  const ulong block_stride = ulong(p.kv_heads) * ulong(kBlock) * D;

  float m = kNegBig, l = 0.0f;
  floatE o[N];
  #pragma clang loop unroll(full)
  for (int n = 0; n < N; ++n) o[n] = floatE(0.0f);
  const int start = kWindowed ? max(0, positions[t] + 1 - p.window) : 0;  // the oldest key this query reads
  const int first = start - start % kAhead;
  // A split takes a run of neighbouring keys, a multiple of kAhead long. kAhead divides the block size
  // (the host checks), so the kAhead keys of one step sit in one block and need one table lookup.
  const int chunk = max(1, (kv_len - first + p.splits * kAhead - 1) / (p.splits * kAhead)) * kAhead;
  const int end = min(kv_len, first + (split + 1) * chunk);
  for (int i = first + split * chunk; i < end; i += kAhead) {
    const int blk = bt[i / kBlock];
    if (blk < 0 || blk >= p.num_blocks) continue;
    const ulong at = ulong(blk) * block_stride + head_off + ulong(i % kBlock) * D;
    device const T *ks = kp + at, *vs = vp + at;
    vecE k[kAhead][N], v[kAhead][N];
    #pragma clang loop unroll(full)
    for (int a = 0; a < kAhead; ++a)
      for (int n = 0; n < N; ++n) k[a][n] = *(device const vecE *)(ks + a * D + n * 32 * E);
    #pragma clang loop unroll(full)
    for (int a = 0; a < kAhead; ++a)
      for (int n = 0; n < N; ++n) v[a][n] = *(device const vecE *)(vs + a * D + n * 32 * E);
    #pragma clang loop unroll(full)
    for (int a = 0; a < kAhead; ++a) {
      // No branch on the tail, a break here cost 1.3x: a key past the end (or before the window) gets weight
      // 0, and its value is replaced by 0, because that slot can hold anything, NaN included.
      const bool in = i + a < end && (!kWindowed || i + a >= start);
      float qk = dot(qv[0], floatE(k[a][0]));
      #pragma clang loop unroll(full)
      for (int n = 1; n < N; ++n) qk += dot(qv[n], floatE(k[a][n]));
      const float s = select(kNegBig, simd_sum(qk), in);
      const float mn = max(m, s);
      const float f = fast::exp2(m - mn), e = select(0.0f, fast::exp2(s - mn), in);
      m = mn;
      l = l * f + e;
      #pragma clang loop unroll(full)
      for (int n = 0; n < N; ++n) o[n] = o[n] * f + e * select(floatE(0.0f), floatE(v[a][n]), in);
    }
  }
  const ulong pi = (ulong(r) * ulong(p.heads) + ulong(hq)) * ulong(p.splits) + ulong(split);
  #pragma clang loop unroll(full)
  for (int n = 0; n < N; ++n)
    *(device floatE *)(part_o + pi * D + n * 32 * E + lane * E) = l > 0.0f ? o[n] / l : floatE(0.0f);
  if (lane == 0) part_ml[pi] = float2(m, l);
}

// Second pass: merges the splits. Threadgroup = (query head, row); each simdgroup owns some dimensions
// and its lanes share the splits. A sink joins here, after the merge, so it counts once however many splits.
template <typename T, int D>
[[kernel]] void paged_decode_reduce(device const float *part_o [[buffer(0)]], device const float2 *part_ml [[buffer(1)]],
                                    device const int *query_start [[buffer(2)]], device T *out [[buffer(3)]],
                                    constant AttnParams &p [[buffer(4)]],
                                    device const uchar *sinks [[buffer(5), function_constant(kSink)]],
                                    uint3 tgp [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint nsg [[simdgroups_per_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint lanes [[threads_per_simdgroup]]) {
  const int hq = tgp.x, r = tgp.y;
  const int t = query_start[r];
  if (kGeneral && query_start[r + 1] - t != 1) return;
  const ulong base = (ulong(r) * ulong(p.heads) + ulong(hq)) * ulong(p.splits);
  float M = kNegBig;
  for (int s = lane; s < p.splits; s += lanes) M = max(M, part_ml[base + s].x);
  M = simd_max(M);
  float sink = kNegBig;
  if (kSink) {
    sink = sink_log2(sinks, hq);
    M = max(M, sink);
  }
  float L = 0.0f;
  for (int s = lane; s < p.splits; s += lanes) L += part_ml[base + s].y * fast::exp2(part_ml[base + s].x - M);
  L = simd_sum(L);
  if (kSink) L += fast::exp2(sink - M);
  device T *row = out + (ulong(t) * ulong(p.heads) + ulong(hq)) * D;
  for (int d = sg * 4; d < D; d += nsg * 4) {
    float4 O = 0.0f;
    for (int s = lane; s < p.splits; s += lanes) {
      const float w = part_ml[base + s].y * fast::exp2(part_ml[base + s].x - M);
      O += w * *(device const float4 *)(part_o + (base + s) * D + d);
    }
    O = simd_sum(O);
    if (lane == 0) *(device vec<T, 4> *)(row + d) = vec<T, 4>(L > 0.0f ? O / L : float4(0.0f));
  }
}

// ---------------------------------------------------------------------------------------------------
// Prefill and chunked prefill: rows with two or more query tokens. Threadgroup = (tile, kv head). A tile
// is up to tile_tokens consecutive tokens of ONE row; its query matrix stacks (token, group head) pairs,
// tile_tokens * group <= NSG * 8 rows, 8 per simdgroup, so all heads of a kv head share each key tile.
// Per key tile of BK keys: K and V are gathered from the pool into threadgroup memory, S = Q K^T and
// O += P V run on 8x8 simdgroup matrices in float, and softmax is online per query row.
//
// The loop structure is MLX's steel attention (mlx/backend/metal/kernels/steel/attn, v0.33.0, MIT).
//
// With a window the key tiles start at the one that holds the oldest key of the tile's first query, and each
// query row masks the keys older than its own window.
//
// The 8x8 fragment layout is MLX steel's too: lane l holds row fm, columns fn and fn + 1, where
// qid = l / 4, fm = (qid & 4) + (l / 2) % 4, fn = (qid & 2) * 2 + (l % 2) * 2. The four lanes of one row
// differ in lane bits 0 and 3, so a row reduction is two xor shuffles (1 and 8). Needs 32-lane simdgroups.
inline thread float2 &elems(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }
// Whether a query row that reads keys oldest .. newest reads `key`.
inline bool reads(int key, int oldest, int newest) { return key <= newest && (!kWindowed || key >= oldest); }

template <typename T, int D, int NSG>
[[kernel]] void paged_prefill(device const T *q [[buffer(0)]], device const T *kp [[buffer(1)]],
                              device const T *vp [[buffer(2)]], device const int *block_table [[buffer(3)]],
                              device const int *query_start [[buffer(4)]], device const int *positions [[buffer(5)]],
                              device T *out [[buffer(6)]], constant AttnParams &p [[buffer(9)]],
                              device const uchar *sinks [[buffer(10), function_constant(kSink)]],
                              uint3 tgp [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  // Keys per tile, one block-table lookup each. 16 against 32 with 128-element heads, KV 4096: 4.4 to 5.4 ms
  // against 5.9 to 6.1 (M4 Max, 2026-12-29). MLX uses 16 for these heads and 32 for 64-element ones (UNMEASURED here).
  constexpr int BK = 16;
  constexpr int LK = BK + 8;    // row stride of the keys, stored transposed: ks[d][key]
  constexpr int LV = D + 8;     // row stride of the values: vs[key][d]. The pads spread rows over banks.
  constexpr int QR = NSG * 8;   // query rows per threadgroup
  constexpr int NT = NSG * 32;  // threads
  constexpr int DC = D / 8;     // 8-element chunks per head row
  constexpr int LQ = D + 8;     // row stride of the queries
  threadgroup T qs[QR * LQ];
  threadgroup T kv[D * LK];     // the keys, then the values, of one tile
  threadgroup T *ks = kv;
  threadgroup T *vs = kv;
  threadgroup int info[3];
  threadgroup int tpos[QR];
  const int G = kGroup, TT = p.tile_tokens, h = tgp.y;

  // Find this threadgroup's tile. Tiles are numbered over rows with >= 2 tokens; the numbering runs
  // backwards so the tiles with the most keys (a row's last ones) start first.
  if (sg == 0) {
    int total = 0;
    for (int b0 = 0; b0 < p.rows; b0 += kSimd) {
      const int r = b0 + lane;
      const int len = r < p.rows ? query_start[r + 1] - query_start[r] : 0;
      total += simd_sum(len >= 2 ? (len + TT - 1) / TT : 0);
    }
    const int target = total - 1 - int(tgp.x);
    int found_row = -1, found_t0 = -1, found_t1 = -1;
    if (target >= 0) {
      int run = 0;
      for (int b0 = 0; b0 < p.rows; b0 += kSimd) {
        const int r = b0 + lane;
        const int len = r < p.rows ? query_start[r + 1] - query_start[r] : 0;
        const int c = len >= 2 ? (len + TT - 1) / TT : 0;
        const int lo = run + simd_prefix_exclusive_sum(c);
        if (c > 0 && target >= lo && target < lo + c) {
          found_row = r;
          found_t0 = query_start[r] + (target - lo) * TT;
          found_t1 = min(found_t0 + TT, query_start[r + 1]);
        }
        run += simd_sum(c);
      }
    }
    found_row = simd_max(found_row);
    found_t0 = simd_max(found_t0);
    found_t1 = simd_max(found_t1);
    if (lane == 0) {
      info[0] = found_row;
      info[1] = found_t0;
      info[2] = found_t1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row = info[0];
  if (row < 0) return;
  const int t0 = info[1], nt = info[2] - t0;
  if (tid < QR) tpos[tid] = int(tid) < nt ? positions[t0 + tid] : -1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int maxpos = -1;
  for (int i = 0; i < nt; ++i) maxpos = max(maxpos, tpos[i]);
  const int minpos = nt == TT ? tpos[0] : -1;  // a short tile has unused rows, which read no key
  const int cap = p.max_blocks * kBlock;
  const int kv_len = min(maxpos + 1, cap);

  const ushort qid = lane / 4;
  const ushort fm = (qid & 4) + (lane / 2) % 4;
  const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
  const int qr = int(sg) * 8 + fm;
  const int ti = qr / G, g = qr % G;
  const bool qvalid = ti < nt;
  const int lim = qvalid ? min(tpos[ti], cap - 1) : -1;  // last key position this query row reads
  const int low = kWindowed && qvalid ? tpos[ti] + 1 - p.window : 0;  // and the first, when there is a window
  // Keys from all_from on are inside every query row's window. kt0 starts the first key tile any row reads.
  const int all_from = kWindowed ? maxpos + 1 - p.window : 0;
  const int kt0 = kWindowed ? max(0, tpos[0] + 1 - p.window) / BK * BK : 0;

  // Queries stay in threadgroup memory: 16 fragments of them in registers beside the output spill.
  for (int c = tid; c < QR * DC; c += NT) {
    const int qrow = c / DC, dc = c % DC, qt = qrow / G;
    device const T *src = q + (ulong(t0 + (qt < nt ? qt : 0)) * ulong(p.heads) + ulong(h * G + qrow % G)) * D + dc * 8;
    threadgroup vec<T, 4> *dst = (threadgroup vec<T, 4> *)(qs + qrow * LQ + dc * 8);
    dst[0] = *(device const vec<T, 4> *)src;
    dst[1] = *(device const vec<T, 4> *)(src + 4);
  }
  simdgroup_float8x8 of[DC];
  #pragma clang loop unroll(full)
  for (int kd = 0; kd < DC; ++kd) of[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup const T *qr8 = qs + qr * LQ + fn;
  float m = kNegBig, l = 0.0f;
  // The online softmax starts from the sink: a score of weight 1 whose value is zero. Every query is in exactly
  // one tile, so it counts once.
  if (kSink && qvalid) {
    m = sink_log2(sinks, h * G + g);
    l = 1.0f;
  }
  device const int *bt = block_table + ulong(row) * ulong(p.max_blocks);

  for (int kt = kt0; kt < kv_len; kt += BK) {
    // Keys at or below every query's position, and inside every window, need no mask.
    const bool open = kt + BK - 1 <= minpos && kt + BK <= kv_len && (!kWindowed || kt >= all_from);
    const int blk = bt[kt / kBlock];
    const bool have = blk >= 0 && blk < p.num_blocks;
    const ulong at = ((ulong(have ? blk : 0) * ulong(p.kv_heads) + ulong(h)) * ulong(kBlock) + ulong(kt % kBlock)) * D;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = tid; c < BK * DC; c += NT) {
      const int key = c / DC, dc = c % DC, kpos = kt + key;
      vec<T, 4> k0 = vec<T, 4>(0), k1 = vec<T, 4>(0);
      if (have && kpos < kv_len) {
        device const T *src = kp + at + key * D + dc * 8;
        k0 = *(device const vec<T, 4> *)src;
        k1 = *(device const vec<T, 4> *)(src + 4);
      }
      threadgroup T *dst = ks + dc * 8 * LK + key;
      for (int e = 0; e < 4; ++e) dst[e * LK] = k0[e];
      for (int e = 0; e < 4; ++e) dst[(e + 4) * LK] = k1[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q K^T for 8 query rows x BK keys.
    simdgroup_float8x8 sf[BK / 8];
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < BK / 8; ++kk) sf[kk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // simdgroup_barrier(mem_none) keeps the compiler from moving every load to the top of the loop.
    #pragma clang loop unroll(full)
    for (int kd = 0; kd < DC; ++kd) {
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_float8x8 q8;
      elems(q8) = float2(float(qr8[kd * 8]), float(qr8[kd * 8 + 1]));
      simdgroup_float8x8 kt8[BK / 8];
      #pragma clang loop unroll(full)
      for (int kk = 0; kk < BK / 8; ++kk) {
        threadgroup const T *kr = ks + (kd * 8 + fm) * LK + kk * 8 + fn;
        elems(kt8[kk]) = float2(float(kr[0]), float(kr[1]));
      }
      simdgroup_barrier(mem_flags::mem_none);
      #pragma clang loop unroll(full)
      for (int kk = 0; kk < BK / 8; ++kk) simdgroup_multiply_accumulate(sf[kk], q8, kt8[kk], sf[kk]);
    }
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < BK / 8; ++kk) elems(sf[kk]) *= p.scale_log2;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = tid; c < BK * DC; c += NT) {
      const int key = c / DC, dc = c % DC, kpos = kt + key;
      vec<T, 4> v0 = vec<T, 4>(0), v1 = vec<T, 4>(0);
      if (have && kpos < kv_len) {
        device const T *src = vp + at + key * D + dc * 8;
        v0 = *(device const vec<T, 4> *)src;
        v1 = *(device const vec<T, 4> *)(src + 4);
      }
      threadgroup vec<T, 4> *dst = (threadgroup vec<T, 4> *)(vs + key * LV + dc * 8);
      dst[0] = v0;
      dst[1] = v1;
    }

    // Online softmax per query row; masked keys get probability 0.
    float mt = kNegBig;
    for (int kk = 0; kk < BK / 8; ++kk) {
      const int key0 = kt + kk * 8 + fn;
      const float2 s = elems(sf[kk]);
      if (open || reads(key0, low, lim)) mt = max(mt, s.x);
      if (open || reads(key0 + 1, low, lim)) mt = max(mt, s.y);
    }
    mt = max(mt, simd_shuffle_xor(mt, ushort(1)));
    mt = max(mt, simd_shuffle_xor(mt, ushort(8)));
    const float mn = max(m, mt);
    const float fac = fast::exp2(m - mn);
    float rs = 0.0f;
    for (int kk = 0; kk < BK / 8; ++kk) {
      const int key0 = kt + kk * 8 + fn;
      float2 rel = elems(sf[kk]) - mn;
      // A row whose window starts after this tile still has mn = kNegBig: keep exp2 away from infinity.
      if (kWindowed) rel = min(rel, float2(0.0f));
      float2 pr = fast::exp2(rel);
      if (!open) pr = float2(reads(key0, low, lim) ? pr.x : 0.0f, reads(key0 + 1, low, lim) ? pr.y : 0.0f);
      elems(sf[kk]) = pr;
      rs += pr.x + pr.y;
    }
    rs += simd_shuffle_xor(rs, ushort(1));
    rs += simd_shuffle_xor(rs, ushort(8));
    l = l * fac + rs;
    m = mn;
    for (int dd = 0; dd < DC; ++dd) elems(of[dd]) *= fac;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += P V.
    #pragma clang loop unroll(full)
    for (int dd = 0; dd < DC; ++dd) {
      #pragma clang loop unroll(full)
      for (int kk = 0; kk < BK / 8; ++kk) {
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_float8x8 v8;
        threadgroup const T *vr = vs + (kk * 8 + fm) * LV + dd * 8 + fn;
        elems(v8) = float2(float(vr[0]), float(vr[1]));
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(of[dd], sf[kk], v8, of[dd]);
      }
    }
  }

  if (qvalid) {
    device T *orow = out + (ulong(t0 + ti) * ulong(p.heads) + ulong(h * G + g)) * D;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int dd = 0; dd < DC; ++dd) {
      const float2 o = elems(of[dd]) * inv;
      orow[dd * 8 + fn] = T(o.x);
      orow[dd * 8 + fn + 1] = T(o.y);
    }
  }
}

#define instantiate_attention(tn, T, D)                                             \
  instantiate_kernel("paged_decode_" #tn "_" #D, paged_decode, T, D)               \
  instantiate_kernel("paged_decode_reduce_" #tn "_" #D, paged_decode_reduce, T, D) \
  instantiate_kernel("paged_prefill_" #tn "_" #D, paged_prefill, T, D, 4)

instantiate_attention(f16, half, 64)
instantiate_attention(f16, half, 128)
instantiate_attention(bf16, bfloat, 64)
instantiate_attention(bf16, bfloat, 128)
instantiate_attention(f16, half, 256)
instantiate_attention(bf16, bfloat, 256)
