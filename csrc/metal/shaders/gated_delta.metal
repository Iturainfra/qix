// Gated DeltaNet kernels (gated_delta.cpp). The math is mlx-lm 0.32.2's GatedDeltaNet
// (mlx_lm/models/qwen3_5.py, gated_delta.py). T is the activation type; sums and state are float.
//
// Buffers of one step, C = conv_dim, t = token:
//   projected [t, C] and conv [t, C]: q (key_heads x key_dim), k (same), v (value_heads x value_dim).
// Request state of one layer: the conv window [kernel - 1, C] of T, oldest row first, padded to 16 bytes, then
// float [value_heads, key_dim, value_dim].

// row_scale, load4 and NormParams: the RMS norm helpers.
#include "tensor_ops.metal"

struct GdnParams {
  uint tokens, rows, conv_dim, kernel_width;
  uint key_heads, value_heads, key_dim, value_dim;
  ulong state_bytes, matrix_offset;  // one slot, and where its recurrent matrices start
  float qk_eps;
};

inline float gdn_silu(float x) {
  // Two forms of x * sigmoid(x), so that exp never overflows.
  const float z = exp(-fabs(x));
  return x >= 0.0f ? x / (1.0f + z) : x * z / (1.0f + z);
}

inline uint gdn_row_of(device const int *query_start, uint rows, uint t) {
  uint lo = 0, hi = rows - 1;
  while (lo < hi) {
    const uint mid = (lo + hi) / 2;
    if (uint(query_start[mid + 1]) > t) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

// What one token of one row convolves over: the row's tokens, and its saved window when it has one.
template <typename T>
struct GdnRow {
  uint start, local;          // the row's first token, and this token's position in the row
  device const T *window;     // null when the row starts from zero
};

template <typename T>
inline GdnRow<T> gdn_row(uint t, constant GdnParams &p, device const int *query_start, device const int *slots,
                         device const int *fresh, device const char *states) {
  const uint r = gdn_row_of(query_start, p.rows, t);
  const uint start = uint(query_start[r]);
  const int slot = slots[r];
  device const T *window = nullptr;
  if (slot >= 0 && fresh[r] == 0) window = (device const T *)(states + ulong(slot) * p.state_bytes);
  return {start, t - start, window};
}

// silu of the causal depthwise convolution at one channel. weight: [conv_dim, kernel], the last tap on this token.
template <typename T, typename W>
inline float gdn_conv_at(device const T *in, device const W *weight, GdnRow<T> row, uint c, constant GdnParams &p) {
  const uint width = p.kernel_width;
  float acc = 0.0f;
  for (uint j = 0; j < width; ++j) {
    const int i = int(row.local + j) - int(width - 1);
    float x = 0.0f;
    if (i >= 0) x = float(in[ulong(row.start + uint(i)) * p.conv_dim + c]);
    else if (row.window) x = float(row.window[ulong(int(width - 1) + i) * p.conv_dim + c]);
    acc += x * float(weight[ulong(c) * width + j]);
  }
  return gdn_silu(acc);
}

// One threadgroup per (token, q or k head): convolution, silu, then the L2 norm over the head. q also takes the
// 1 / sqrt(key_dim) of the readout.
template <typename T, typename W>
kernel void gdn_conv_qk(device const T *in [[buffer(0)]], device const W *weight [[buffer(1)]],
                        device T *out [[buffer(2)]], constant GdnParams &p [[buffer(3)]],
                        device const int *query_start [[buffer(4)]], device const int *slots [[buffer(5)]],
                        device const int *fresh [[buffer(6)]], device const char *states [[buffer(7)]],
                        threadgroup float *partial [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint2 group_size [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint groups [[simdgroups_per_threadgroup]]) {
  const uint head = group.x, token = group.y, threads = group_size.x;
  const GdnRow<T> row = gdn_row<T>(token, p, query_start, slots, fresh, states);
  const uint first = head * p.key_dim;
  device T *to = out + ulong(token) * p.conv_dim + first;
  float sq = 0.0f;
  for (uint i = t; i < p.key_dim; i += threads) {
    const T v = T(gdn_conv_at(in, weight, row, first + i, p));
    to[i] = v;
    sq += float(v) * float(v);
  }
  sq = simd_sum(sq);
  if (lane == 0) partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f;
  for (uint g = lane; g < groups; g += 32) sum += partial[g];
  float scale = rsqrt(simd_sum(sum) + p.qk_eps);
  if (head < p.key_heads) scale *= rsqrt(float(p.key_dim));
  for (uint i = t; i < p.key_dim; i += threads) to[i] = T(float(to[i]) * scale);
}

template <typename T, typename W>
kernel void gdn_conv_v(device const T *in [[buffer(0)]], device const W *weight [[buffer(1)]],
                       device T *out [[buffer(2)]], constant GdnParams &p [[buffer(3)]],
                       device const int *query_start [[buffer(4)]], device const int *slots [[buffer(5)]],
                       device const int *fresh [[buffer(6)]], device const char *states [[buffer(7)]],
                       uint2 pos [[thread_position_in_grid]]) {
  const uint c = 2 * p.key_heads * p.key_dim + pos.x;
  const GdnRow<T> row = gdn_row<T>(pos.y, p, query_start, slots, fresh, states);
  out[ulong(pos.y) * p.conv_dim + c] = T(gdn_conv_at(in, weight, row, c, p));
}

// gates[t, head] = (decay g = exp(-exp(A_log) * softplus(a + dt_bias)), write strength beta = sigmoid(b)).
template <typename T, typename A, typename B>
kernel void gdn_gates(device const T *a [[buffer(0)]], device const T *b [[buffer(1)]],
                      device const A *a_log [[buffer(2)]], device const B *dt_bias [[buffer(3)]],
                      device float2 *gates [[buffer(4)]], constant GdnParams &p [[buffer(5)]],
                      uint2 pos [[thread_position_in_grid]]) {
  const ulong i = ulong(pos.y) * p.value_heads + pos.x;
  const float x = float(a[i]) + float(dt_bias[pos.x]);
  const float softplus = max(x, 0.0f) + log(1.0f + exp(-fabs(x)));
  const float y = float(b[i]);
  const float z = exp(-fabs(y));
  gates[i] = float2(exp(-exp(float(a_log[pos.x])) * softplus), y >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z));
}

// The window moves forward by the row's n tokens: new[w] = (window ++ projected)[n + w]. One thread per channel
// walks w upwards, so it reads an entry before it writes over it. Elements are copied as bits (f16 or bf16).
kernel void gdn_window(device const ushort *in [[buffer(0)]], device char *states [[buffer(1)]],
                       constant GdnParams &p [[buffer(2)]], device const int *query_start [[buffer(3)]],
                       device const int *slots [[buffer(4)]], device const int *fresh [[buffer(5)]],
                       uint2 pos [[thread_position_in_grid]]) {
  const uint c = pos.x, r = pos.y;
  const int slot = slots[r];
  if (slot < 0) return;
  const uint start = uint(query_start[r]);
  const uint n = uint(query_start[r + 1]) - start;
  const uint keep = p.kernel_width - 1;
  device ushort *window = (device ushort *)(states + ulong(slot) * p.state_bytes);
  for (uint w = 0; w < keep; ++w) {
    const uint src = n + w;
    ushort value = 0;
    if (src >= keep) value = in[ulong(start + src - keep) * p.conv_dim + c];
    else if (fresh[r] == 0) value = window[ulong(src) * p.conv_dim + c];
    window[ulong(w) * p.conv_dim + c] = value;
  }
}

// ---- The recurrence ----
//
// One value column of one head is independent of the others: it needs the whole key dimension and nothing else.
// So kGdnLanes lanes of a SIMD-group own one column, 4 * kGdnVecs keys each, and keep their part of the state in
// registers while they walk the row's tokens. No lane talks to another SIMD-group: there are no barriers.
constant int kGdnLanes [[function_constant(0)]];  // a power of two, at most 32
constant int kGdnVecs [[function_constant(1)]];   // at most 8

inline float gdn_column_sum(float x) {
  for (int offset = 1; offset < kGdnLanes; offset <<= 1) x += simd_shuffle_xor(x, ushort(offset));
  return x;
}

template <typename T>
kernel void gdn_recurrence(device const T *conv [[buffer(0)]], device const float2 *gates [[buffer(1)]],
                           device T *out [[buffer(2)]], constant GdnParams &p [[buffer(3)]],
                           device const int *query_start [[buffer(4)]], device const int *slots [[buffer(5)]],
                           device const int *fresh [[buffer(6)]], device char *states [[buffer(7)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sgs [[simdgroups_per_threadgroup]]) {
  const uint lanes = uint(kGdnLanes), vecs = uint(kGdnVecs);
  const uint columns = 32 / lanes;
  const uint dv = (group.x * sgs + sg) * columns + lane / lanes;
  if (dv >= p.value_dim) return;
  const uint hv = group.y, row = group.z;
  const uint hk = hv / (p.value_heads / p.key_heads);
  const uint first = (lane % lanes) * 4 * vecs;  // this lane's first key
  const uint start = uint(query_start[row]), end = uint(query_start[row + 1]);
  const int slot = slots[row];

  device float *matrix = nullptr;
  if (slot >= 0)
    matrix = (device float *)(states + ulong(slot) * p.state_bytes + p.matrix_offset) +
             ulong(hv) * p.key_dim * p.value_dim + ulong(first) * p.value_dim + dv;
  float4 state[8];
  const bool load = matrix && fresh[row] == 0;
  for (uint i = 0; i < vecs; ++i) {
    float4 s = 0.0f;
    if (load)
      for (uint j = 0; j < 4; ++j) s[j] = matrix[ulong(4 * i + j) * p.value_dim];
    state[i] = s;
  }

  const uint key_total = p.key_heads * p.key_dim;
  for (uint t = start; t < end; ++t) {
    const ulong token = ulong(t) * p.conv_dim;
    device const T *q = conv + token + hk * p.key_dim + first;
    device const T *k = conv + token + key_total + hk * p.key_dim + first;
    const float2 gate = gates[ulong(t) * p.value_heads + hv];
    float4 key[8];
    float part = 0.0f;
    for (uint i = 0; i < vecs; ++i) {
      state[i] *= gate.x;
      key[i] = load4(k + 4 * i);
      part += dot(state[i], key[i]);
    }
    const float v = float(conv[token + 2 * key_total + hv * p.value_dim + dv]);
    const float delta = (v - gdn_column_sum(part)) * gate.y;
    part = 0.0f;
    for (uint i = 0; i < vecs; ++i) {
      state[i] += key[i] * delta;
      part += dot(state[i], load4(q + 4 * i));
    }
    const float y = gdn_column_sum(part);
    if (lane % lanes == 0) out[(ulong(t) * p.value_heads + hv) * p.value_dim + dv] = T(y);
  }

  if (matrix)
    for (uint i = 0; i < vecs; ++i)
      for (uint j = 0; j < 4; ++j) matrix[ulong(4 * i + j) * p.value_dim] = state[i][j];
}

// The gated norm, in place: y = rms_norm(y) * weight * silu(z), over one value head. One threadgroup per
// (token, value head).
template <typename T, typename W>
kernel void gdn_gated_norm(device T *y [[buffer(0)]], device const T *z [[buffer(1)]],
                           device const W *weight [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                           threadgroup float *partial [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                           uint2 grid [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]],
                           uint2 group_size [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint groups [[simdgroups_per_threadgroup]]) {
  const uint threads = group_size.x;
  const ulong at = (ulong(group.y) * grid.x + group.x) * p.dim;
  device vec<T, 4> *to = (device vec<T, 4> *)(y + at);
  device const vec<T, 4> *gate = (device const vec<T, 4> *)(z + at);
  float sq = 0.0f;
  for (uint i = t; i < p.dim / 4; i += threads) sq += length_squared(float4(to[i]));
  const float scale = row_scale(sq, p, partial, sg, lane, groups);
  for (uint i = t; i < p.dim / 4; i += threads) {
    const float4 g = float4(gate[i]);
    const float4 silu = float4(gdn_silu(g.x), gdn_silu(g.y), gdn_silu(g.z), gdn_silu(g.w));
    to[i] = vec<T, 4>(float4(to[i]) * scale * load4(weight + 4 * i) * silu);
  }
}

#define GDN_CONV(T, TS, W, WS)                                                                                  \
  template [[host_name("gdn_conv_qk_" TS "_" WS)]] kernel void gdn_conv_qk<T, W>(                              \
      device const T *, device const W *, device T *, constant GdnParams &, device const int *,                \
      device const int *, device const int *, device const char *, threadgroup float *, uint2, uint, uint2,    \
      uint, uint, uint);                                                                                       \
  template [[host_name("gdn_conv_v_" TS "_" WS)]] kernel void gdn_conv_v<T, W>(                                \
      device const T *, device const W *, device T *, constant GdnParams &, device const int *,                \
      device const int *, device const int *, device const char *, uint2);
#define GDN_NORM(T, TS, W, WS)                                                                                 \
  template [[host_name("gdn_gated_norm_" TS "_" WS)]] kernel void gdn_gated_norm<T, W>(                        \
      device T *, device const T *, device const W *, constant NormParams &, threadgroup float *, uint2,      \
      uint2, uint, uint2, uint, uint, uint);
#define GDN_GATES(T, TS, A, AS, B, BS)                                                                         \
  template [[host_name("gdn_gates_" TS "_" AS "_" BS)]] kernel void gdn_gates<T, A, B>(                        \
      device const T *, device const T *, device const A *, device const B *, device float2 *,                 \
      constant GdnParams &, uint2);
#define GDN_GATES_B(T, TS, A, AS) \
  GDN_GATES(T, TS, A, AS, half, "f16") GDN_GATES(T, TS, A, AS, bfloat, "bf16") GDN_GATES(T, TS, A, AS, float, "f32")
#define GDN_RECURRENCE(T, TS)                                                                                   \
  template [[host_name("gdn_recurrence_" TS)]] kernel void gdn_recurrence<T>(                                   \
      device const T *, device const float2 *, device T *, constant GdnParams &, device const int *,           \
      device const int *, device const int *, device char *, uint3, uint, uint, uint);
#define GDN_ALL(T, TS)                                                                                          \
  SECOND(GDN_CONV, T, TS)                                                                                       \
  SECOND(GDN_NORM, T, TS)                                                                                       \
  GDN_GATES_B(T, TS, half, "f16") GDN_GATES_B(T, TS, bfloat, "bf16") GDN_GATES_B(T, TS, float, "f32")          \
  GDN_RECURRENCE(T, TS)
GDN_ALL(half, "f16")
GDN_ALL(bfloat, "bf16")
