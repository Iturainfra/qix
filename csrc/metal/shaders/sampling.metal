#include <metal_stdlib>
using namespace metal;

// One-pass-per-statistic sampler, one threadgroup per logits row. Same filters as
// csrc/sampling/fused_sample.cu: each of top_k, top_p and min_p gives a floor on
// e_i = exp((x_i - max) / T) computed over the whole allowed row; the largest floor wins.
//
// Method for top_k and top_p: no sort and no candidate list. The bits of a float in [0, 1] sort like
// the float, so the floor is found 6 bits at a time from a 64-bin histogram (5 passes, 30 bits).
// It ends on the exact value of the k-th largest e_i (or of the e_i that reaches the top_p mass),
// for any k, any ties and any vocabulary. Threadgroup memory: under 16 KB. Its loops must stay rolled:
// unrolled, the backend took 80 s to build the pipeline on an M4 Max.
//
// The draw is one Philox-4x32-10 uniform keyed by (seed, step), inverted over the kept mass in token
// order. NaN is tested on the raw bits: the library is compiled with fast math.

struct SampleRow {
  float temperature, top_p, min_p;
  int top_k;
  uint seed_lo, seed_hi, step;
  int store_slot;
};

struct SampleParams {
  uint vocab, has_mask;
};

constant uint kNone = 0xffffffffu;
constant uint kBins = 64;

// Reads logit i. False for a NaN. An infinity becomes +-1e4, as in fused_sample.cu.
template <bool BF16>
inline bool read_logit(device const ushort *logits, uint i, thread float &v) {
  const ushort u = logits[i];
  const ushort mag = u & 0x7fff;
  const ushort inf = BF16 ? 0x7f80 : 0x7c00;
  if (mag > inf) return false;
  if (mag == inf)
    v = (u & 0x8000) ? -1e4f : 1e4f;
  else
    v = BF16 ? as_type<float>(uint(u) << 16) : float(as_type<half>(u));
  return true;
}

inline bool allowed(device const uint *mask, bool has_mask, uint i) {
  return !has_mask || ((mask[i >> 5] >> (i & 31)) & 1u) != 0u;
}

// e_i of an allowed, non-NaN token; 0 for every other token.
template <bool BF16>
inline float weight_of(device const ushort *logits, device const uint *mask, bool has_mask, uint i, float lmax,
                       float inv_t) {
  float v;
  if (!allowed(mask, has_mask, i) || !read_logit<BF16>(logits, i, v)) return 0.0f;
  return exp((v - lmax) * inv_t);
}

// The largest floor f such that the tokens with e_i >= f number at least `goal` (by_mass false), or
// hold at least the fraction `goal` of the mass (by_mass true). Every thread returns the same value.
template <bool BF16>
inline float floor_of(device const ushort *logits, device const uint *mask, bool has_mask, uint lo, uint hi,
                      float lmax, float inv_t, bool by_mass, float goal, threadgroup float *hist, uint sg,
                      uint lane, uint groups) {
  uint prefix = 0;
  float above = 0.0f;
  float target = goal;
  #pragma clang loop unroll(disable)
  for (int shift = 24; shift >= 0; shift -= 6) {
    float local[kBins] = {0.0f};
    #pragma clang loop unroll(disable)
    for (uint i = lo; i < hi; ++i) {
      const float e = weight_of<BF16>(logits, mask, has_mask, i, lmax, inv_t);
      const uint bits = as_type<uint>(e);
      if (bits == 0u || ((bits >> shift) >> 6) != prefix) continue;
      local[(bits >> shift) & (kBins - 1)] += by_mass ? e : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(disable)
    for (uint b = 0; b < kBins; ++b) {
      const float s = simd_sum(local[b]);
      if (lane == 0) hist[sg * kBins + b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bin[kBins];
    float total = 0.0f;
    #pragma clang loop unroll(disable)
    for (int b = kBins - 1; b >= 0; --b) {
      float m = 0.0f;
      #pragma clang loop unroll(disable)
      for (uint g = 0; g < groups; ++g) m += hist[g * kBins + b];
      bin[b] = m;
      total += m;
    }
    if (by_mass && shift == 24) target = goal * total;
    // When rounding keeps the running sum below the target, the lowest occupied bin is the answer.
    uint pick = 0;
    float before = above;
    float acc = above;
    #pragma clang loop unroll(disable)
    for (int b = kBins - 1; b >= 0; --b) {
      if (bin[b] == 0.0f) continue;
      pick = uint(b);
      before = acc;
      acc += bin[b];
      if (acc >= target) break;
    }
    above = before;
    prefix = (prefix << 6) | pick;
  }
  return as_type<float>(prefix);
}

// Philox-4x32-10 as csrc/sampling/spec_verify.cuh, with subseq = ctr = 0.
inline float philox_uniform(uint k0, uint k1, uint step) {
  uint c0 = step, c1 = 0, c2 = 0, c3 = 0;
  for (int r = 0; r < 10; ++r) {
    const uint hi0 = mulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
    const uint hi1 = mulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return float(c0 >> 8) * (1.0f / 16777216.0f);
}

template <bool BF16>
kernel void sample_rows(device const ushort *logits [[buffer(0)]], device const SampleRow *rows [[buffer(1)]],
                        device const uint *mask_all [[buffer(2)]], device int *tokens [[buffer(3)]],
                        device int *last_token [[buffer(4)]], constant SampleParams &p [[buffer(5)]],
                        threadgroup float *vals [[threadgroup(0)]], threadgroup uint *ids [[threadgroup(1)]],
                        threadgroup float *hist [[threadgroup(2)]], uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint groups [[simdgroups_per_threadgroup]]) {
  const SampleRow r = rows[row];
  const bool has_mask = p.has_mask != 0;
  device const ushort *x = logits + ulong(row) * p.vocab;
  device const uint *mask = has_mask ? mask_all + ulong(row) * ((p.vocab + 31) / 32) : mask_all;
  // Each thread owns one contiguous part, so thread order is token order.
  const uint chunk = (p.vocab + threads - 1) / threads;
  const uint lo = min(t * chunk, p.vocab);
  const uint hi = min(lo + chunk, p.vocab);

  float best = 0.0f;
  uint best_i = kNone;
  for (uint i = lo; i < hi; ++i) {
    float v;
    if (!allowed(mask, has_mask, i) || !read_logit<BF16>(x, i, v)) continue;
    if (best_i == kNone || v > best) {
      best = v;
      best_i = i;
    }
  }
  vals[t] = best;
  ids[t] = best_i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lmax = 0.0f;
  uint argmax = kNone;
  for (uint k = 0; k < threads; ++k) {
    if (ids[k] != kNone && (argmax == kNone || vals[k] > lmax)) {
      lmax = vals[k];
      argmax = ids[k];
    }
  }
  // No token is allowed or every allowed logit is NaN: token 0, as in fused_sample.cu.
  int token = argmax == kNone ? 0 : int(argmax);

  const bool greedy = r.temperature == 0.0f || r.top_k == 1 || r.top_p <= 0.0f || argmax == kNone;
  if (!greedy) {
    const float inv_t = 1.0f / (r.temperature > 0.0f ? max(r.temperature, 1e-6f) : 1.0f);
    float floor_e = r.min_p > 0.0f ? min(r.min_p, 1.0f) : 0.0f;
    if (r.top_k > 0 && uint(r.top_k) < p.vocab)
      floor_e = max(floor_e, floor_of<BF16>(x, mask, has_mask, lo, hi, lmax, inv_t, false, float(r.top_k), hist,
                                            sg, lane, groups));
    if (r.top_p < 1.0f)
      floor_e = max(floor_e, floor_of<BF16>(x, mask, has_mask, lo, hi, lmax, inv_t, true, r.top_p, hist, sg, lane,
                                            groups));
    float mass = 0.0f;
    for (uint i = lo; i < hi; ++i) {
      const float e = weight_of<BF16>(x, mask, has_mask, i, lmax, inv_t);
      if (e > 0.0f && e >= floor_e) mass += e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vals[t] = mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0; k < threads; ++k) total += vals[k];
    const float target = philox_uniform(r.seed_lo, r.seed_hi, r.step) * total;
    // The part that holds the target; the last part with mass when rounding leaves the target past the end.
    uint owner = kNone;
    float before = 0.0f, acc = 0.0f;
    for (uint k = 0; k < threads; ++k) {
      if (vals[k] <= 0.0f) continue;
      owner = k;
      before = acc;
      acc += vals[k];
      if (target < acc) break;
    }
    if (t == owner) {
      float c = 0.0f;
      uint picked = argmax;
      for (uint i = lo; i < hi; ++i) {
        const float e = weight_of<BF16>(x, mask, has_mask, i, lmax, inv_t);
        if (!(e > 0.0f && e >= floor_e)) continue;
        picked = i;
        c += e;
        if (c > target - before) break;
      }
      ids[0] = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owner != kNone) token = int(ids[0]);
  }
  if (t == 0) {
    tokens[row] = token;
    if (r.store_slot >= 0) last_token[r.store_slot] = token;
  }
}

template [[host_name("sample_f16")]] kernel void sample_rows<false>(
    device const ushort *, device const SampleRow *, device const uint *, device int *, device int *,
    constant SampleParams &, threadgroup float *, threadgroup uint *, threadgroup float *, uint, uint, uint, uint,
    uint, uint);
template [[host_name("sample_bf16")]] kernel void sample_rows<true>(
    device const ushort *, device const SampleRow *, device const uint *, device int *, device int *,
    constant SampleParams &, threadgroup float *, threadgroup uint *, threadgroup float *, uint, uint, uint, uint,
    uint, uint);

// Greedy in two dispatches. Each threadgroup of the first finds the best token of one part of one row
// and writes (value bits, id); the second picks the best part. Parts are in token order, so a tie goes
// to the lowest id, as in sample_rows.
struct ArgmaxParams {
  uint vocab, parts;
  int store;
};

template <bool BF16>
kernel void argmax_part(device const ushort *logits [[buffer(0)]], device uint2 *best [[buffer(1)]],
                        constant ArgmaxParams &p [[buffer(2)]], threadgroup float *vals [[threadgroup(0)]],
                        threadgroup uint *ids [[threadgroup(1)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 t2 [[thread_position_in_threadgroup]], uint2 n2 [[threads_per_threadgroup]]) {
  const uint t = t2.x, threads = n2.x, size = (p.vocab + p.parts - 1) / p.parts;
  const uint lo = min(tg.x * size, p.vocab), hi = min(lo + size, p.vocab);
  device const ushort *x = logits + ulong(tg.y) * p.vocab;
  float b = 0.0f;
  uint id = kNone;
  for (uint i = lo + t; i < hi; i += threads) {
    float v;
    if (!read_logit<BF16>(x, i, v)) continue;
    if (id == kNone || v > b) {
      b = v;
      id = i;
    }
  }
  vals[t] = b;
  ids[t] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  for (uint k = 1; k < threads; ++k)
    if (ids[k] != kNone && (id == kNone || vals[k] > b || (vals[k] == b && ids[k] < id))) {
      b = vals[k];
      id = ids[k];
    }
  best[tg.y * p.parts + tg.x] = uint2(as_type<uint>(b), id);
}
template [[host_name("argmax_part_f16")]] kernel void argmax_part<false>(device const ushort *, device uint2 *,
    constant ArgmaxParams &, threadgroup float *, threadgroup uint *, uint2, uint2, uint2);
template [[host_name("argmax_part_bf16")]] kernel void argmax_part<true>(device const ushort *, device uint2 *,
    constant ArgmaxParams &, threadgroup float *, threadgroup uint *, uint2, uint2, uint2);

kernel void argmax_pick(device const uint2 *best [[buffer(0)]], device int *tokens [[buffer(1)]],
                        device int *last_token [[buffer(3)]], constant ArgmaxParams &p [[buffer(2)]],
                        uint row [[thread_position_in_grid]]) {
  float b = 0.0f;
  uint id = kNone;
  for (uint k = 0; k < p.parts; ++k) {
    const uint2 e = best[row * p.parts + k];
    if (e.y != kNone && (id == kNone || as_type<float>(e.x) > b)) {
      b = as_type<float>(e.x);
      id = e.y;
    }
  }
  const int token = id == kNone ? 0 : int(id);
  tokens[row] = token;
  last_token[p.store + int(row)] = token;
}

kernel void resolve_in_flight(device int *ids [[buffer(0)]], device const int *source [[buffer(1)]],
                              device const int *last_token [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  if (source[t] >= 0) ids[t] = last_token[source[t]];
}
