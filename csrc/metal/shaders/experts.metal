// The MXFP4 kernels: the mixture-of-experts feed-forward (experts.cpp) and the plain MXFP4 matmul
// (quantized_matmul.cpp). This is its own library: MLX's fp_quantized.h and quantized.h declare the
// same names, so one translation unit cannot hold both.
//
// The matmul bodies are MLX v0.33.0's fp_qmv_impl and fp_qmm_t_impl (shaders/mlx, MIT). The expert
// kernels call them with the pointers moved to one expert, so the expert number can be read on the GPU.
//
// T is the activation type, half or bfloat. Sums are float.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"
// clang-format on

using namespace metal;

// Element i of a float tensor whose type is known at run time: 0 = no tensor, 1 = f16, 2 = bf16, 3 = f32.
inline float load_float(device const uchar *p, ulong i, uint kind) {
  switch (kind) {
    case 1: return float(((device const half *)p)[i]);
    case 2: return float(((device const bfloat *)p)[i]);
    case 3: return ((device const float *)p)[i];
    default: return 0.0f;
  }
}

// ---------------------------------------------------------------------------- router

struct TopkParams {
  uint experts, per_token, bias_kind;
};

// One thread per token: the per_token largest of logits + bias, a tie going to the lower expert, and
// the softmax over those alone. `place` gets the identity, which is where an expert's output lands
// when the slots are not grouped. A slot is one (token, choice) pair: t * per_token + j.
template <typename T>
kernel void moe_topk(device const T *logits [[buffer(0)]], device const uchar *bias [[buffer(1)]],
                     device int *chosen [[buffer(2)]], device float *weight [[buffer(3)]],
                     device uint *place [[buffer(4)]], constant TopkParams &p [[buffer(5)]],
                     uint t [[thread_position_in_grid]]) {
  const uint first = t * p.per_token;
  for (uint j = 0; j < p.per_token; ++j) {
    int best = -1;
    float value = 0.0f;
    for (uint e = 0; e < p.experts; ++e) {
      bool taken = false;
      for (uint m = 0; m < j; ++m) taken = taken || chosen[first + m] == int(e);
      if (taken) continue;
      const float v = float(logits[ulong(t) * p.experts + e]) + load_float(bias, e, p.bias_kind);
      if (best < 0 || v > value) {
        best = int(e);
        value = v;
      }
    }
    chosen[first + j] = best;
    weight[first + j] = value;
    place[first + j] = first + j;
  }
  const float top = weight[first];
  float sum = 0.0f;
  for (uint j = 0; j < p.per_token; ++j) {
    const float v = exp(weight[first + j] - top);
    weight[first + j] = v;
    sum += v;
  }
  for (uint j = 0; j < p.per_token; ++j) weight[first + j] /= sum;
}

// ---------------------------------------------------------------------------- grouping by expert

// One thread per expert e. Its slots go to order[base .. base + count), base being the number of slots
// of lower experts, in slot order. Each expert writes its own range only.
kernel void moe_sort(device const int *chosen [[buffer(0)]], device uint *order [[buffer(1)]],
                     device uint *place [[buffer(2)]], device int *row_expert [[buffer(3)]],
                     device uint *count [[buffer(4)]], constant uint &slots [[buffer(5)]],
                     uint e [[thread_position_in_grid]]) {
  uint base = 0, mine = 0;
  for (uint i = 0; i < slots; ++i) {
    const uint x = uint(chosen[i]);
    base += x < e;
    mine += x == e;
  }
  count[e] = mine;
  for (uint i = 0; i < slots; ++i) {
    if (uint(chosen[i]) != e) continue;
    order[base] = i;
    place[i] = base;
    row_expert[base] = int(e);
    ++base;
  }
}

// Up to 32 consecutive grouped rows of one expert: one tile of the matrix-matrix kernel.
struct Tile {
  uint expert, start, count;
};

struct PlanParams {
  uint experts, max_tiles;
};

// One thread: cuts every expert's range into tiles. The rest of the max_tiles entries are empty.
kernel void moe_plan(device const uint *count [[buffer(0)]], device Tile *tiles [[buffer(1)]],
                     constant PlanParams &p [[buffer(2)]]) {
  uint n = 0, base = 0;
  for (uint e = 0; e < p.experts; ++e) {
    for (uint s = 0; s < count[e]; s += 32) tiles[n++] = {e, base + s, min(32u, count[e] - s)};
    base += count[e];
  }
  for (; n < p.max_tiles; ++n) tiles[n] = {0, 0, 0};
}

// out row i = x row of the token that slot order[i] belongs to. 16-bit elements, copied as bits.
kernel void moe_pack(device const ushort *x [[buffer(0)]], device const uint *order [[buffer(1)]],
                     device ushort *out [[buffer(2)]], constant uint2 &p [[buffer(3)]] /* cols, per_token */,
                     uint2 pos [[thread_position_in_grid]]) {
  out[ulong(pos.y) * p.x + pos.x] = x[ulong(order[pos.y] / p.y) * p.x + pos.x];
}

// ---------------------------------------------------------------------------- expert multiply

struct ExpertParams {
  int K, N;
  uint weight_words;    // uint32 per expert
  uint scale_bytes;     // per expert
  uint rows_per_input;  // moe_expert_qmv: output rows that share one row of x
};

// One threadgroup per (slot, 8 output rows): y[slot] = x[slot / rows_per_input] * W[expert[slot]]^T.
// The grid is {slots, ceil(N / 8)}, the threadgroup {32, 2}, as MLX dispatches fp_qmv.
template <typename T>
kernel void moe_expert_qmv(device const uint32_t *w [[buffer(0)]], device const uint8_t *scales [[buffer(1)]],
                           device const T *x [[buffer(2)]], device T *y [[buffer(3)]],
                           device const int *expert [[buffer(4)]], constant ExpertParams &p [[buffer(5)]],
                           uint3 tid [[threadgroup_position_in_grid]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]],
                           uint simd_lid [[thread_index_in_simdgroup]]) {
  const ulong e = ulong(expert[tid.x]);
  fp_qmv_impl<T, 32, 4, false>(w + e * p.weight_words, scales + e * p.scale_bytes, nullptr,
                               x + ulong(tid.x / p.rows_per_input) * p.K, y + ulong(tid.x) * p.N, p.K, p.N,
                               uint3(0, tid.y, 0), simd_gid, simd_lid);
}

// The row count of a tile, in the constant address space, where fp_qmm_t_impl takes it.
constant int kTileRows[33] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                              17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

// One threadgroup per (32 output rows, tile): y[tile rows] = x[tile rows] * W[tile.expert]^T, x and y in
// grouped order. N is a multiple of 32: it is the column count of the projection before or after. An empty
// tile returns at once. Threadgroup {32, 2, 2}, as MLX dispatches fp_qmm_t.
template <typename T>
kernel void moe_expert_qmm(device const uint32_t *w [[buffer(0)]], device const uint8_t *scales [[buffer(1)]],
                           device const T *x [[buffer(2)]], device T *y [[buffer(3)]],
                           device const Tile *tiles [[buffer(4)]], constant ExpertParams &p [[buffer(5)]],
                           uint3 tid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]],
                           uint simd_lid [[thread_index_in_simdgroup]]) {
  const Tile tile = tiles[tid.y];
  if (tile.count == 0) return;
  using TW = conditional_t<use_fp4_half_loader<T, 32, 4>(), half, T>;
  threadgroup T Xs[32 * (32 + 16 / sizeof(T))];
  threadgroup TW Ws[32 * (32 + 16 / sizeof(T))];
  const ulong e = ulong(tile.expert);
  fp_qmm_t_impl<T, 32, 4, false, true, T, 32, 32, 32>(
      w + e * p.weight_words, scales + e * p.scale_bytes, nullptr, x + ulong(tile.start) * p.K,
      y + ulong(tile.start) * p.N, Xs, Ws, p.K, p.N, kTileRows[tile.count], p.K, uint3(tid.x, 0, 0), lid, simd_gid,
      simd_lid);
}

// ---------------------------------------------------------------------------- activation and sum

struct ActParams {
  uint cols, gate_kind, up_kind;
  float limit;
};

// Both projections get their bias, then the clamped SwiGLU of mlx-lm's swiglu_oai: the gate is capped
// from above, up is clipped to +-limit, out = (up + 1) * gate * sigmoid(1.702 gate). In place in gate.
template <typename T>
kernel void moe_swiglu(device T *gate [[buffer(0)]], device const T *up [[buffer(1)]],
                       device const int *expert [[buffer(2)]], device const uchar *gate_bias [[buffer(3)]],
                       device const uchar *up_bias [[buffer(4)]], constant ActParams &p [[buffer(5)]],
                       uint2 pos [[thread_position_in_grid]]) {
  const ulong i = ulong(pos.y) * p.cols + pos.x;
  const ulong b = ulong(expert[pos.y]) * p.cols + pos.x;
  const float g = min(float(gate[i]) + load_float(gate_bias, b, p.gate_kind), p.limit);
  const float u = clamp(float(up[i]) + load_float(up_bias, b, p.up_kind), -p.limit, p.limit);
  // Two forms of the sigmoid, so that exp never overflows.
  const float a = 1.702f * g;
  const float z = exp(-fabs(a));
  const float sig = a >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
  gate[i] = T((u + 1.0f) * g * sig);
}

struct CombineParams {
  uint cols, per_token, bias_kind;
};

// out[t] = sum over j of weight[t, j] * (y[place[slot]] + bias of its expert), slot = t * per_token + j.
template <typename T>
kernel void moe_combine(device const T *y [[buffer(0)]], device const int *expert [[buffer(1)]],
                        device const uint *place [[buffer(2)]], device const float *weight [[buffer(3)]],
                        device const uchar *bias [[buffer(4)]], device T *out [[buffer(5)]],
                        constant CombineParams &p [[buffer(6)]], uint2 pos [[thread_position_in_grid]]) {
  float sum = 0.0f;
  for (uint j = 0; j < p.per_token; ++j) {
    const uint slot = pos.y * p.per_token + j;
    const uint row = place[slot];
    sum += weight[slot] * (float(y[ulong(row) * p.cols + pos.x]) +
                           load_float(bias, ulong(expert[row]) * p.cols + pos.x, p.bias_kind));
  }
  out[ulong(pos.y) * p.cols + pos.x] = T(sum);
}

// ---------------------------------------------------------------------------- plain MXFP4 matmul

// out[i] += bias[column of i].
template <typename T>
kernel void mxfp4_add_bias(device T *out [[buffer(0)]], device const uchar *bias [[buffer(1)]],
                           constant uint2 &p [[buffer(2)]] /* cols, bias kind */,
                           uint2 pos [[thread_position_in_grid]]) {
  const ulong i = ulong(pos.y) * p.x + pos.x;
  out[i] = T(float(out[i]) + load_float(bias, pos.x, p.y));
}

// clang-format off
#define tnd_experts(T)                                                                             \
  template [[host_name("moe_topk_" #T)]] [[kernel]] decltype(moe_topk<T>) moe_topk<T>;             \
  template [[host_name("moe_expert_qmv_" #T)]] [[kernel]] decltype(moe_expert_qmv<T>) moe_expert_qmv<T>; \
  template [[host_name("moe_expert_qmm_" #T)]] [[kernel]] decltype(moe_expert_qmm<T>) moe_expert_qmm<T>; \
  template [[host_name("moe_swiglu_" #T)]] [[kernel]] decltype(moe_swiglu<T>) moe_swiglu<T>;       \
  template [[host_name("moe_combine_" #T)]] [[kernel]] decltype(moe_combine<T>) moe_combine<T>;    \
  template [[host_name("mxfp4_add_bias_" #T)]] [[kernel]] decltype(mxfp4_add_bias<T>) mxfp4_add_bias<T>; \
  instantiate_kernel("mxfp4_qmv_" #T, fp_qmv, T, 32, 4, false, false)                              \
  instantiate_kernel("mxfp4_qmm_t_" #T "_alN_0", fp_qmm_t, T, 32, 4, false, false, false)          \
  instantiate_kernel("mxfp4_qmm_t_" #T "_alN_1", fp_qmm_t, T, 32, 4, false, true, false)

tnd_experts(float16_t)
tnd_experts(bfloat16_t)
// clang-format on
