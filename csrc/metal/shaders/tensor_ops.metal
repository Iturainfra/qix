#include <metal_stdlib>
using namespace metal;

// Elementwise, embedding, norm and gather kernels. T is the activation type; sums are float.

template <typename T>
kernel void add_elems(device const T *a [[buffer(0)]], device const T *b [[buffer(1)]], device T *out [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = T(float(a[i]) + float(b[i]));
}

template <typename T>
kernel void silu_mul_elems(device const T *gate [[buffer(0)]], device const T *up [[buffer(1)]],
                           device T *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const float x = float(gate[i]);
  // Two forms of x * sigmoid(x), so that exp never overflows.
  const float z = exp(-fabs(x));
  const float silu = x >= 0.0f ? x / (1.0f + z) : x * z / (1.0f + z);
  out[i] = T(silu * float(up[i]));
}

template <typename T>
kernel void sigmoid_gate_elems(device const T *x [[buffer(0)]], device const T *gate [[buffer(1)]],
                               device T *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const float g = float(gate[i]);
  // Two forms of sigmoid(g), so that exp never overflows.
  const float z = exp(-fabs(g));
  out[i] = T(float(x[i]) * (g >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z)));
}

struct EmbedParams {
  uint rows, cols, bits, group_size;
};

// An id outside [0, rows) gives a row of NaN: the GPU cannot throw, and a wrong row would pass unseen.
template <typename T, typename S>
kernel void quantized_embedding_rows(device const int *ids [[buffer(0)]], device const uint *weight [[buffer(1)]],
                                     device const S *scales [[buffer(2)]], device const S *biases [[buffer(3)]],
                                     device T *out [[buffer(4)]], constant EmbedParams &p [[buffer(5)]],
                                     uint2 pos [[thread_position_in_grid]]) {
  const uint j = pos.x;
  const ulong dst = ulong(pos.y) * p.cols + j;
  const int id = ids[pos.y];
  if (id < 0 || uint(id) >= p.rows) {
    out[dst] = T(as_type<float>(0x7fc00000u));
    return;
  }
  const uint per_word = 32 / p.bits;
  const uint word = weight[ulong(id) * (p.cols / per_word) + j / per_word];
  const uint q = (word >> ((j % per_word) * p.bits)) & ((1u << p.bits) - 1u);
  const ulong g = ulong(id) * (p.cols / p.group_size) + j / p.group_size;
  out[dst] = T(float(scales[g]) * float(q) + float(biases[g]));
}

struct NormParams {
  uint dim;
  float eps;
};

// One threadgroup per row, four elements a thread at a time. The weight is read element by element: a checkpoint
// aligns it to 2 bytes only.
inline float row_scale(float sq, constant NormParams &p, threadgroup float *partial, uint sg, uint lane, uint groups) {
  sq = simd_sum(sq);
  if (lane == 0) partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f;
  for (uint g = lane; g < groups; g += 32) sum += partial[g];
  return rsqrt(simd_sum(sum) / float(p.dim) + p.eps);
}
template <typename W>
inline float4 load4(device const W *w) {
  return float4(float(w[0]), float(w[1]), float(w[2]), float(w[3]));
}

template <typename T, typename W>
kernel void rms_norm_rows(device const T *x [[buffer(0)]], device const W *weight [[buffer(1)]],
                          device T *out [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                          threadgroup float *partial [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint groups [[simdgroups_per_threadgroup]]) {
  device const vec<T, 4> *in = (device const vec<T, 4> *)(x + ulong(row) * p.dim);
  device vec<T, 4> *to = (device vec<T, 4> *)(out + ulong(row) * p.dim);
  float sq = 0.0f;
  for (uint i = t; i < p.dim / 4; i += threads) sq += length_squared(float4(in[i]));
  const float scale = row_scale(sq, p, partial, sg, lane, groups);
  for (uint i = t; i < p.dim / 4; i += threads) to[i] = vec<T, 4>(float4(in[i]) * scale * load4(weight + 4 * i));
}

// h += delta, then out = the RMS norm of h: add_elems and rms_norm_rows in one dispatch.
template <typename T, typename W>
kernel void add_rms_norm_rows(device T *h [[buffer(0)]], device const W *weight [[buffer(1)]],
                              device T *out [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                              device const T *delta [[buffer(4)]], threadgroup float *partial [[threadgroup(0)]],
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint groups [[simdgroups_per_threadgroup]]) {
  device vec<T, 4> *sum = (device vec<T, 4> *)(h + ulong(row) * p.dim);
  device const vec<T, 4> *add = (device const vec<T, 4> *)(delta + ulong(row) * p.dim);
  device vec<T, 4> *to = (device vec<T, 4> *)(out + ulong(row) * p.dim);
  float sq = 0.0f;
  for (uint i = t; i < p.dim / 4; i += threads) {
    const vec<T, 4> v = vec<T, 4>(float4(sum[i]) + float4(add[i]));
    sum[i] = v;
    sq += length_squared(float4(v));
  }
  const float scale = row_scale(sq, p, partial, sg, lane, groups);
  for (uint i = t; i < p.dim / 4; i += threads) to[i] = vec<T, 4>(float4(sum[i]) * scale * load4(weight + 4 * i));
}

// Copies 16-bit elements as bits, so one kernel serves f16 and bf16.
kernel void gather_rows_u16(device const ushort *x [[buffer(0)]], device const int *rows [[buffer(1)]],
                            device ushort *out [[buffer(2)]], constant uint &dim [[buffer(3)]],
                            uint2 pos [[thread_position_in_grid]]) {
  out[ulong(pos.y) * dim + pos.x] = x[ulong(rows[pos.y]) * dim + pos.x];
}

#define ADD_SILU(T, S)                                                                                  \
  template [[host_name("add_" S)]] kernel void add_elems<T>(device const T *, device const T *,         \
                                                            device T *, uint);                          \
  template [[host_name("silu_mul_" S)]] kernel void silu_mul_elems<T>(device const T *, device const T *, \
                                                                      device T *, uint);                  \
  template [[host_name("sigmoid_gate_" S)]] kernel void sigmoid_gate_elems<T>(device const T *,           \
                                                                              device const T *, device T *, uint);
ADD_SILU(half, "f16")
ADD_SILU(bfloat, "bf16")

#define EMBED(T, TS, SC, SS)                                                                                 \
  template [[host_name("embed_" TS "_" SS)]] kernel void quantized_embedding_rows<T, SC>(                    \
      device const int *, device const uint *, device const SC *, device const SC *, device T *,             \
      constant EmbedParams &, uint2);
#define NORM(T, TS, W, WS)                                                                                   \
  template [[host_name("rms_norm_" TS "_" WS)]] kernel void rms_norm_rows<T, W>(                             \
      device const T *, device const W *, device T *, constant NormParams &, threadgroup float *, uint, uint, \
      uint, uint, uint, uint);
#define ADD_NORM(T, TS, W, WS)                                                                               \
  template [[host_name("add_rms_norm_" TS "_" WS)]] kernel void add_rms_norm_rows<T, W>(                     \
      device T *, device const W *, device T *, constant NormParams &, device const T *, threadgroup float *, \
      uint, uint, uint, uint, uint, uint);
#define SECOND(M, T, TS) M(T, TS, half, "f16") M(T, TS, bfloat, "bf16") M(T, TS, float, "f32")
SECOND(EMBED, half, "f16")
SECOND(EMBED, bfloat, "bf16")
SECOND(NORM, half, "f16")
SECOND(NORM, bfloat, "bf16")
SECOND(ADD_NORM, half, "f16")
SECOND(ADD_NORM, bfloat, "bf16")
