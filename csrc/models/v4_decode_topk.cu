// V4 decode top-k for wide lanes: one thread-block cluster per score row, one launch per layer.
//
// Design from SGLang 0.5.23 (Apache-2.0): `topk_small_batch_cluster_kernel` and `TopKCluster` in
// sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh and sglang/kernels/jit/include/sgl_kernel/deepseek_v4/
// topk_impl.cuh (those credit vLLM's csrc/persistent_topk.cuh and FlashInfer's topk.cuh).
//
// What one row computes (row b, its first n = min(n_vis[b], Kc) scores visible, k <= 2,048 picks): the
// k entries with the largest scores, ties to the LOWER entry, -0.0 equal to +0.0 (`order_key`); written
// in ENTRY order as int32 flat ids into the attention arena, bt[b, e * ratio / block_size] * epb +
// e % epb, or -1 where the picked score is +-inf or the block is past the table. A row with n <= k takes
// every visible entry, then -1s. That is `tnd.kernels.v4_index_score.topk_flat_wide` (FlashInfer's
// radix top-k, `.long()`, `_order_flat_kernel`: three launches) id for id, in one launch.
//
// How. A cluster of C CTAs (1,024 threads each) shares one row; rank r owns the r-th of C equal,
// 16-entry-aligned parts of [0, n). For C = 1 a dedicated non-cluster kernel runs with no cluster
// barriers or DSMEM.
//   pass 1   each rank: a 4,096-bin histogram of its part's coarse bins (`coarse_bin_fast`), with
//            aligned 16-byte score vectors cached in dynamic shared memory when they fit so pass 2
//            does not re-read L2.
//   merge    peers read their histogram with `uint4` loads, skip all-zero quads, and add non-zero bins
//            into rank 0's histogram through distributed shared memory (DSMEM); rank 0 folds -0 onto
//            +0 in registers and finds the bin of the k-th largest score (`find_bin_cb`).
//   pass 2   each rank replays its part (from shared memory when cached, else L2): picks (`bin > thr`)
//            and tie candidates (`bin in [tie_lo, thr]`) are written directly to rank 0's arrays with
//            warp-aggregated atomics (no peer staging or post-pass copy loop).
//   finish   rank 0 ranks the tie candidates (`handle_tie`) and writes the k picks in entry order
//            (`write_entry_order`), skipping per-pick `row[e]` infinity checks when no row score can
//            round to +inf and `thr` lies strictly above -inf, and using shifts/masks for power-of-two
//            `block_size` / `epb`.
// Two cases leave the cluster path: a row holding a NaN (the coarse bins of a NaN need the exact
// recount) and a threshold bin of more than 2,048 entries (the refine reads). Rank 0 then selects the
// whole row alone with the prompt op's `select_row`, which handles both; the result is the same.
// Changes from SGLang's kernel: TND's order key and tie rule on every path (SGLang caps the tie
// candidates at 2,048 and drops the rest); pass 2 classifies by the same coarse bin as pass 1 (SGLang
// compares against fp32 bin bounds), so the counts always agree; bf16 scores are read in place; the
// visible count comes from `n_vis`, so no masking pass runs before it; the output is in entry order
// with the sentinel, mapped through the block table.
//
// Cluster size C (the host picks it, `tnd.kernels.v4_index_score.decode_topk_cluster`): about one CTA
// per 12,288 entries of the lane, at most 8, and fewer when the rows outnumber the clusters of that
// size the device runs at once (`v4_decode_topk_clusters`). C = 1 is one CTA per row, the prompt op's
// shape. 16 is allowed (non-portable; the device must hold one). PDL: the kernel's first global read follows `griddepcontrol.wait`; launched with
// the programmatic-serialization attribute when `pdl` is true. Needs sm_90+ (clusters, DSMEM,
// griddepcontrol); on older targets the kernel body is empty and the host refuses the call.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMacros.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <mutex>

#include "v4_topk_rows.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#include <cooperative_groups.h>
#define TND_V4_CLUSTER_BODY 1
#endif

namespace tnd {
namespace {

using namespace v4topk;

constexpr uint32_t kMaxCluster = 16;

// Rank 0's `s` is the row's: the merged histogram, then every pick and tie candidate. Peers only use
// their own `s.u.hist` during pass 1 and merge, then push pass-2 picks and ties straight into rank 0.
struct ClusterSmem {
    Smem s;
    uint32_t fallback;   // rank 0: 1 when rank 0 selects the row alone (`select_row`)
    uint32_t tie_lo;     // rank 0: the lowest coarse bin of the tie candidates
    uint32_t check_inf;  // rank 0: 1 when any picked entry could be +-inf
};

#ifdef TND_V4_CLUSTER_BODY
__device__ __forceinline__ void cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ uint32_t clamp_n_vis(const void* __restrict__ n_vis, int64_t b, int64_t nv_stride,
                                                bool nv64, uint32_t Kc) {
    int64_t nv = Kc;
    if (n_vis != nullptr)
        nv = nv64 ? static_cast<const int64_t*>(n_vis)[b * nv_stride]
                  : static_cast<int64_t>(static_cast<const int32_t*>(n_vis)[b * nv_stride]);
    return static_cast<uint32_t>(min(max(nv, int64_t{0}), static_cast<int64_t>(Kc)));
}

// Warp-aggregated push of picks (`bin > thr`) and tie candidates (`bin in [tie_lo, thr]`) into the
// destination counters/arrays (local shared memory on rank 0 or C = 1; rank 0's DSMEM on peers).
// Both ballots share one pre-branch `__activemask()` so partial head/tail/loop warps never deadlock.
__device__ __forceinline__ void emit_warp_agg(float x, uint32_t e, uint32_t thr, uint32_t tie_lo,
                                              uint32_t lane, uint32_t lane_lt, uint32_t* gt_ctr,
                                              uint32_t* eq_ctr, uint32_t* gt_dst, Tie* eq_dst) {
    const uint32_t bin = coarse_bin_fast(x);
    const bool is_gt = bin > thr;
    const bool is_eq = !is_gt && (bin >= tie_lo);
    const uint32_t active = __activemask();
    const uint32_t m_gt = __ballot_sync(active, is_gt);
    const uint32_t m_eq = __ballot_sync(active, is_eq);
    if (is_gt) {
        const uint32_t leader = static_cast<uint32_t>(__ffs(m_gt) - 1);
        uint32_t base = (lane == leader) ? atomicAdd(gt_ctr, __popc(m_gt)) : 0u;
        base = __shfl_sync(m_gt, base, leader);
        gt_dst[base + __popc(m_gt & lane_lt)] = e;
    }
    if (is_eq) {
        const uint32_t leader = static_cast<uint32_t>(__ffs(m_eq) - 1);
        uint32_t base = (lane == leader) ? atomicAdd(eq_ctr, __popc(m_eq)) : 0u;
        base = __shfl_sync(m_eq, base, leader);
        eq_dst[base + __popc(m_eq & lane_lt)] = Tie{order_key(x), e};
    }
}
#endif

// C = 1 fast path: one 1,024-thread block per row, no cluster dimension, no cluster barriers, no DSMEM.
template <typename T, typename BT>
__global__ __launch_bounds__(kBlock, 1) void v4_decode_topk_single_kernel(
    const T* __restrict__ score, int64_t stride, const void* __restrict__ n_vis, int64_t nv_stride, bool nv64,
    uint32_t Kc, uint32_t k,
    const BT* __restrict__ bt, int64_t bt_stride, uint32_t n_cols, uint32_t ratio, uint32_t block_size,
    uint32_t epb, int32_t* __restrict__ out, int64_t out_stride, bool use_smem_cache) {
#ifdef TND_V4_CLUSTER_BODY
    __shared__ Smem s_buf;
    extern __shared__ uint4 smem_vec[];
    Smem* s = &s_buf;
    const uint32_t tx = threadIdx.x;
    const int64_t b = blockIdx.x;
    pdl_wait();                                            // before the first global read
    const T* row = score + b * stride;
    const uint32_t n = clamp_n_vis(n_vis, b, nv_stride, nv64, Kc);
    int32_t* out_row = out + b * out_stride;
    const BT* bt_row = bt + b * bt_stride;
    const bool bs_pow2 = (block_size & (block_size - 1u)) == 0u;
    const uint32_t bs_shift = bs_pow2 ? static_cast<uint32_t>(__ffs(block_size) - 1) : 0u;
    const bool epb_pow2 = (epb & (epb - 1u)) == 0u;
    const uint32_t epb_mask = epb - 1u;
    bool check_inf = true;
    auto write = [&](uint32_t i, uint32_t e, bool pick) {
        int32_t v = -1;
        if (pick) {
            const uint64_t bi = bs_pow2
                ? ((static_cast<uint64_t>(e) * ratio) >> bs_shift)
                : (static_cast<uint64_t>(e) * ratio / block_size);
            if ((!check_inf || !isinf(to_f(row[e]))) && bi < n_cols) {
                const uint32_t off = epb_pow2 ? (e & epb_mask) : (e % epb);
                v = static_cast<int32_t>(static_cast<int64_t>(__ldg(&bt_row[bi])) * epb + off);
            }
        }
        out_row[i] = v;
    };
    if (n <= k) {
        for (uint32_t i = tx; i < k; i += kBlock) write(i, i, i < n);
        return;
    }
    clear_hist<kHistItems>(s->u.hist, tx);
    if (tx == 0) {
        s->count_gt = s->count_eq = 0u;
        // A row whose threshold bin is never found keeps this count, which is above kMaxTie, so it
        // goes to `select_row` instead of reading an unset `thr`.
        s->thr_equal = ~0u;
    }
    __syncthreads();
    uint4* cache = use_smem_cache ? smem_vec : nullptr;
    if (cache != nullptr) {
        for_each_fill(row, n, cache, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    } else {
        for_each(row, n, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    }
    __syncthreads();
    const bool has_nan = s->u.hist[kNaNBin] != 0u;
    const bool has_pos_inf = s->u.hist[kPosInfBin] != 0u;
    if (!has_nan) {
        find_bin_cb<kHistItems, true, true>(s->u.hist, n, k, s->warp_sum, &s->thr, &s->thr_above,
                                            &s->thr_equal, [](uint32_t, uint32_t, uint32_t) {});
        const uint32_t thr = s->thr;
        if (s->thr_equal <= kMaxTie) {
            const uint32_t tie_lo = thr == kZeroBin ? kNegZeroBin : thr;
            check_inf = has_pos_inf || thr <= kNegInfBin;
            const uint32_t lane = tx & 31u;
            const uint32_t lane_lt = (1u << lane) - 1u;
            if (cache != nullptr) {
                for_each_smem(row, n, cache, [&](float x, uint32_t e) {
                    emit_warp_agg(x, e, thr, tie_lo, lane, lane_lt, &s->count_gt, &s->count_eq, s->out,
                                  s->u.t.ties);
                });
            } else {
                for_each(row, n, [&](float x, uint32_t e) {
                    emit_warp_agg(x, e, thr, tie_lo, lane, lane_lt, &s->count_gt, &s->count_eq, s->out,
                                  s->u.t.ties);
                });
            }
            __syncthreads();
            const uint32_t g = s->count_gt, e = s->count_eq;
            handle_tie(s->u.t.ties, s->out, g, e, k - min(g, k), &s->u.t.th);
            __syncthreads();
            write_entry_order(s, n, k, write);
            return;
        }
    }
    check_inf = true;
    select_row(row, n, k, s);
    write_entry_order(s, n, k, write);
#endif
}

// grid (B, C), cluster (1, C, 1) with C >= 2, kBlock threads. score [B, >= Kc] (row stride `stride`),
// n_vis [B] int32 or int64 (`nv64`, element stride `nv_stride`; null: every row sees Kc), bt [B, n_cols]
// (row stride `bt_stride`) int32 or int64, out [B, k] int32 (row stride `out_stride`).
template <typename T, typename BT>
__global__ __launch_bounds__(kBlock, 1) void v4_decode_topk_kernel(
    const T* __restrict__ score, int64_t stride, const void* __restrict__ n_vis, int64_t nv_stride, bool nv64,
    uint32_t Kc, uint32_t k,
    const BT* __restrict__ bt, int64_t bt_stride, uint32_t n_cols, uint32_t ratio, uint32_t block_size,
    uint32_t epb, int32_t* __restrict__ out, int64_t out_stride, bool use_smem_cache) {
#ifdef TND_V4_CLUSTER_BODY
    namespace cg = cooperative_groups;
    __shared__ ClusterSmem cs;
    extern __shared__ uint4 smem_vec[];
    Smem* s = &cs.s;
    const cg::cluster_group cluster = cg::this_cluster();
    const uint32_t C = cluster.num_blocks();
    const uint32_t rank = cluster.block_rank();
    const uint32_t tx = threadIdx.x;
    const int64_t b = blockIdx.x;
    clear_hist<kHistItems>(s->u.hist, tx);
    if (tx == 0 && rank == 0) {
        s->count_gt = s->count_eq = 0u;
        // Defaults for a row whose threshold bin is never found (a NaN, or no bin matches): rank 0
        // selects it alone. `find_bin_cb`'s matching thread overwrites them after its own barrier.
        cs.fallback = 1u;
        cs.tie_lo = 0u;
        cs.check_inf = 1u;
    }
    __syncthreads();
    // bar-0: rank 0's zeroed histogram and counters are visible to the peers that add into them
    if (rank == 0) cluster_arrive_release(); else cluster_arrive_relaxed();
    pdl_wait();                                            // before the first global read
    const T* row = score + b * stride;
    const uint32_t n = clamp_n_vis(n_vis, b, nv_stride, nv64, Kc);
    int32_t* out_row = out + b * out_stride;
    const BT* bt_row = bt + b * bt_stride;
    const bool bs_pow2 = (block_size & (block_size - 1u)) == 0u;
    const uint32_t bs_shift = bs_pow2 ? static_cast<uint32_t>(__ffs(block_size) - 1) : 0u;
    const bool epb_pow2 = (epb & (epb - 1u)) == 0u;
    const uint32_t epb_mask = epb - 1u;
    bool check_inf = true;
    // `pick`: e is a picked entry (< n). Not a pick, or an infinite score, or a block past the table: -1.
    auto write = [&](uint32_t i, uint32_t e, bool pick) {
        int32_t v = -1;
        if (pick) {
            const uint64_t bi = bs_pow2
                ? ((static_cast<uint64_t>(e) * ratio) >> bs_shift)
                : (static_cast<uint64_t>(e) * ratio / block_size);
            if ((!check_inf || !isinf(to_f(row[e]))) && bi < n_cols) {
                const uint32_t off = epb_pow2 ? (e & epb_mask) : (e % epb);
                v = static_cast<int32_t>(static_cast<int64_t>(__ldg(&bt_row[bi])) * epb + off);
            }
        }
        out_row[i] = v;
    };
    if (n <= k) {                                          // every visible entry, then the -inf picks
        cluster_wait();                                    // bar-0
        if (rank == 0)
            for (uint32_t i = tx; i < k; i += kBlock) write(i, i, i < n);
        return;
    }
    // this rank's part [lo, hi) of the row
    const uint32_t part = ((n + C - 1) / C + 15u) & ~15u;
    const uint32_t lo = min(n, rank * part), hi = min(n, lo + part);
    const uint32_t len = hi - lo;
    uint4* cache = use_smem_cache ? smem_vec : nullptr;
    if (cache != nullptr) {
        for_each_fill(row + lo, len, cache, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    } else {
        for_each(row + lo, len, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    }
    cluster_wait();                                        // bar-0
    __syncthreads();                                       // this rank's histogram is complete
    ClusterSmem* c0 = cluster.map_shared_rank(&cs, 0);
    if (rank != 0) {
        const uint4 h = reinterpret_cast<const uint4*>(s->u.hist)[tx];
        if ((h.x | h.y | h.z | h.w) != 0u) {
            const uint32_t base = tx * 4u;
            if (h.x != 0u) atomicAdd(&c0->s.u.hist[base + 0u], h.x);
            if (h.y != 0u) atomicAdd(&c0->s.u.hist[base + 1u], h.y);
            if (h.z != 0u) atomicAdd(&c0->s.u.hist[base + 2u], h.z);
            if (h.w != 0u) atomicAdd(&c0->s.u.hist[base + 3u], h.w);
        }
        cluster_arrive_release();                          // bar-1: the peers' counts are in rank 0's
    } else {
        cluster_arrive_relaxed();
    }
    cluster_wait();                                        // bar-1
    if (rank == 0) {
        const bool has_nan = s->u.hist[kNaNBin] != 0u;     // the same answer in every thread
        const bool has_pos_inf = s->u.hist[kPosInfBin] != 0u;
        if (!has_nan) {                                    // a NaN keeps the fallback defaults
            // Fold -0 onto +0 in registers and publish thr, tie_lo, fallback, check_inf from the one
            // matching thread (no extra barriers, no redundant s->out clear on the cluster path).
            find_bin_cb<kHistItems, true, false>(
                s->u.hist, n, k, s->warp_sum, &s->thr, &s->thr_above, &s->thr_equal,
                [&](uint32_t bin, uint32_t, uint32_t eq) {
                    cs.fallback = (eq > kMaxTie) ? 1u : 0u;
                    cs.tie_lo = (bin == kZeroBin) ? kNegZeroBin : bin;
                    cs.check_inf = (has_pos_inf || bin <= kNegInfBin) ? 1u : 0u;
                });
        }
        __syncthreads();
        cluster_arrive_release();                          // bar-2: thr, tie_lo, fallback published
    } else {
        cluster_arrive_relaxed();
    }
    cluster_wait();                                        // bar-2
    const bool fallback = c0->fallback != 0u;
    if (!fallback) {
        const uint32_t thr = c0->s.thr, tie_lo = c0->tie_lo;
        const uint32_t lane = tx & 31u;
        const uint32_t lane_lt = (1u << lane) - 1u;
        uint32_t* const gt_ctr = (rank == 0) ? &s->count_gt : &c0->s.count_gt;
        uint32_t* const eq_ctr = (rank == 0) ? &s->count_eq : &c0->s.count_eq;
        uint32_t* const gt_dst = (rank == 0) ? s->out : c0->s.out;
        Tie* const eq_dst = (rank == 0) ? s->u.t.ties : c0->s.u.t.ties;
        // Total gt stays below k and total eq at most kMaxTie across the cluster; peers write directly
        // into rank 0's arrays via warp-aggregated atomics (no staging or copy loop).
        if (cache != nullptr) {
            for_each_smem(row + lo, len, cache, [&](float x, uint32_t e) {
                emit_warp_agg(x, lo + e, thr, tie_lo, lane, lane_lt, gt_ctr, eq_ctr, gt_dst, eq_dst);
            });
        } else {
            for_each(row + lo, len, [&](float x, uint32_t e) {
                emit_warp_agg(x, lo + e, thr, tie_lo, lane, lane_lt, gt_ctr, eq_ctr, gt_dst, eq_dst);
            });
        }
    }
    // bar-3: release on every rank so rank 0's own local writes and peers' DSMEM writes are both
    // visible to rank 0 after cluster_wait(); no CTA touches another's memory after it.
    cluster_arrive_release();
    cluster_wait();
    if (rank != 0) return;
    if (fallback) {
        check_inf = true;
        select_row(row, n, k, s);
    } else {
        check_inf = cs.check_inf != 0u;
        const uint32_t g = s->count_gt, e = s->count_eq;
        handle_tie(s->u.t.ties, s->out, g, e, k - min(g, k), &s->u.t.th);
        __syncthreads();
    }
    write_entry_order(s, n, k, write);
#endif
}

// The dynamic shared memory one kernel may take on each device. Slot d holds the cap in bytes plus
// one; 0 means device d is not resolved yet. A launch reads its slot with one atomic load and takes
// no lock. torch addresses at most C10_COMPILE_TIME_MAX_GPUS devices. A function-local static of
// this type is zero-initialized before any launch.
struct DynSmemCap {
    std::atomic<uint32_t> slot[C10_COMPILE_TIME_MAX_GPUS];
};

// The row cache's byte budget for `kern` on device `dev`: the device's opt-in shared memory per
// block (cudaDevAttrMaxSharedMemoryPerBlockOptin) minus the kernel's static shared memory
// (cudaFuncGetAttributes), rounded down to 16 bytes, so it is derived from the GPU and the kernel
// with no literal. Resolved once per (kernel, device) on the first eager launch, which also sets
// cudaFuncAttributeMaxDynamicSharedMemorySize to it. Two threads that race on the first launch
// both compute the same value. Inside a stream capture an unresolved slot answers 0 (the row is
// read again from L2) and stays unresolved, because cudaFuncSetAttribute is not called while
// capturing. Whether caching a row part above 128 KiB beats re-reading it from L2 is UNMEASURED.
template <typename Kern>
uint32_t dyn_smem_cap(DynSmemCap& cache, Kern kern, int dev, cudaStream_t st) {
    TORCH_CHECK(dev >= 0 && dev < C10_COMPILE_TIME_MAX_GPUS, "v4_decode_topk: device index ", dev,
                " is outside torch's device range");
    std::atomic<uint32_t>& slot = cache.slot[dev];
    const uint32_t got = slot.load(std::memory_order_acquire);
    if (got != 0u) return got - 1u;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0u;
    }
    if (status != cudaStreamCaptureStatusNone) return 0u;
    uint32_t cap = 0u;
    int optin = 0;
    cudaFuncAttributes fa = {};
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        cudaFuncGetAttributes(&fa, kern) == cudaSuccess) {
        if (static_cast<size_t>(optin) > fa.sharedSizeBytes)
            cap = static_cast<uint32_t>(static_cast<size_t>(optin) - fa.sharedSizeBytes) & ~15u;
        if (cap != 0u && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(cap)) != cudaSuccess) {
            (void)cudaGetLastError();
            cap = 0u;
        }
    } else {
        (void)cudaGetLastError();
    }
    slot.store(cap + 1u, std::memory_order_release);
    return cap;
}

template <typename T, typename BT>
void launch(const torch::Tensor& score, const std::optional<torch::Tensor>& n_vis, const torch::Tensor& bt, int64_t ratio,
            int64_t block_size, int64_t epb, torch::Tensor& out, int64_t C, bool pdl, cudaStream_t st) {
    constexpr uint32_t V = 16u / sizeof(T);
    const uint32_t Kc = static_cast<uint32_t>(score.size(1));
    const uint32_t Cu = static_cast<uint32_t>(C);
    const uint32_t max_part = (C == 1) ? Kc : (((Kc + Cu - 1u) / Cu + 15u) & ~15u);
    const uint32_t max_nvec = max_part / V;
    const uint32_t need_bytes = max_nvec * 16u;
    const int dev = score.get_device();
    const T* sp = reinterpret_cast<const T*>(score.data_ptr());
    const void* nv = n_vis.has_value() ? n_vis->data_ptr() : nullptr;
    const int64_t nvs = n_vis.has_value() ? n_vis->stride(0) : 0;
    const bool nv64 = n_vis.has_value() && n_vis->scalar_type() == at::kLong;

    cudaLaunchConfig_t cfg = {};
    cfg.blockDim = dim3(kBlock, 1, 1);
    cfg.stream = st;
    if (C == 1) {
        auto* kern = &v4_decode_topk_single_kernel<T, BT>;
        static DynSmemCap single_cap;                      // one per (T, BT) instantiation
        const uint32_t cap = dyn_smem_cap(single_cap, kern, dev, st);
        const bool use_cache = (need_bytes > 0u) && (need_bytes <= cap);
        cfg.gridDim = dim3(static_cast<unsigned>(score.size(0)), 1, 1);
        cfg.dynamicSmemBytes = use_cache ? need_bytes : 0u;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = pdl ? attr : nullptr;
        cfg.numAttrs = pdl ? 1 : 0;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, sp, static_cast<int64_t>(score.stride(0)), nv, nvs, nv64,
                                          Kc, static_cast<uint32_t>(out.size(1)), bt.data_ptr<BT>(),
                                          static_cast<int64_t>(bt.stride(0)), static_cast<uint32_t>(bt.size(1)),
                                          static_cast<uint32_t>(ratio), static_cast<uint32_t>(block_size),
                                          static_cast<uint32_t>(epb), out.data_ptr<int32_t>(),
                                          static_cast<int64_t>(out.stride(0)), use_cache));
        return;
    }

    auto* kern = &v4_decode_topk_kernel<T, BT>;
    if (C > 8) {
        static std::once_flag once;
        std::call_once(once, [&] {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        });
    }
    static DynSmemCap cluster_cap;                         // one per (T, BT) instantiation
    const uint32_t cap = dyn_smem_cap(cluster_cap, kern, dev, st);
    const bool use_cache = (need_bytes > 0u) && (need_bytes <= cap);
    cfg.gridDim = dim3(static_cast<unsigned>(score.size(0)), static_cast<unsigned>(C), 1);
    cfg.dynamicSmemBytes = use_cache ? need_bytes : 0u;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = static_cast<unsigned>(C);
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, sp, static_cast<int64_t>(score.stride(0)), nv, nvs, nv64,
                                      Kc, static_cast<uint32_t>(out.size(1)), bt.data_ptr<BT>(),
                                      static_cast<int64_t>(bt.stride(0)), static_cast<uint32_t>(bt.size(1)),
                                      static_cast<uint32_t>(ratio), static_cast<uint32_t>(block_size),
                                      static_cast<uint32_t>(epb), out.data_ptr<int32_t>(),
                                      static_cast<int64_t>(out.stride(0)), use_cache));
}

// How many clusters of C CTAs of this kernel the device runs at once (cudaOccupancyMaxActiveClusters;
// 0 when a cluster of C does not fit). A cluster's CTAs sit in one GPC, so a B200 holds fewer clusters
// of 8 or 16 than its 148 SMs suggest.
int64_t active_clusters(int64_t C) {
    auto* kern = &v4_decode_topk_kernel<float, int32_t>;
    if (C > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, static_cast<unsigned>(C), 1);
    cfg.blockDim = dim3(kBlock, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = static_cast<unsigned>(C);
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kern, &cfg) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return clusters;
}

}  // namespace

// How many clusters of C CTAs (a power of two in [1, 16]) the device of `like` runs at once: 0 below
// sm_90 or when a cluster of C does not fit; for C = 1, the SM count.
int64_t v4_decode_topk_clusters(torch::Tensor like, int64_t C) {
    TORCH_CHECK(like.is_cuda(), "v4_decode_topk_clusters: a CUDA tensor names the device");
    TORCH_CHECK(C >= 1 && C <= kMaxCluster && (C & (C - 1)) == 0,
                "v4_decode_topk_clusters: C must be a power of two in [1, 16], got ", C);
    const c10::cuda::CUDAGuard guard(like.device());
    const int dev = like.get_device();
    int major = 0, sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (major < 9) return 0;
    return C == 1 ? sms : active_clusters(C);
}

// score [B, >= Kc] fp32 or bf16 (unit column stride, any row stride), n_vis [B] int32 or int64, any stride
// (each row's visible count; None: Kc), bt [B, n_cols] int32 or int64 (unit column stride), out [B, k] int32 (unit column stride), k <=
// min(2048, Kc), Kc < 2^24. cluster: the CTAs per row, a power of two in [1, 16] that
// `v4_decode_topk_clusters` says the device holds. pdl: launch with programmatic stream serialization.
void v4_decode_topk(torch::Tensor score, std::optional<torch::Tensor> n_vis, torch::Tensor bt, int64_t ratio,
                    int64_t block_size, int64_t epb, torch::Tensor out, int64_t cluster, bool pdl) {
    TORCH_CHECK(score.is_cuda() && score.dim() == 2 && score.stride(1) == 1,
                "v4_decode_topk: score must be a CUDA [B, Kc] tensor with unit column stride");
    TORCH_CHECK(score.scalar_type() == at::kFloat || score.scalar_type() == at::kBFloat16,
                "v4_decode_topk: score must be fp32 or bf16");
    const int64_t B = score.size(0), Kc = score.size(1);
    TORCH_CHECK(Kc < (int64_t{1} << kIdxBits), "v4_decode_topk: rows wider than 2^24 entries");
    TORCH_CHECK(!n_vis.has_value() ||
                    (n_vis->dim() == 1 && n_vis->size(0) == B &&
                     (n_vis->scalar_type() == at::kInt || n_vis->scalar_type() == at::kLong) &&
                     n_vis->device() == score.device()),
                "v4_decode_topk: n_vis must be an int32/int64 [B] on the score's device");
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) == B && bt.stride(1) == 1 &&
                    (bt.scalar_type() == at::kInt || bt.scalar_type() == at::kLong),
                "v4_decode_topk: bt must be an int32/int64 [B, n_cols] with unit column stride");
    TORCH_CHECK(out.scalar_type() == at::kInt && out.dim() == 2 && out.size(0) == B && out.stride(1) == 1,
                "v4_decode_topk: out must be an int32 [B, k] with unit column stride");
    const int64_t k = out.size(1);
    TORCH_CHECK(k >= 1 && k <= kMaxK && k <= Kc, "v4_decode_topk: 1 <= k <= min(2048, Kc), got k=", k);
    TORCH_CHECK(cluster >= 1 && cluster <= kMaxCluster && (cluster & (cluster - 1)) == 0,
                "v4_decode_topk: cluster must be a power of two in [1, 16], got ", cluster);
    TORCH_CHECK(ratio >= 1 && block_size >= 1 && epb >= 1, "v4_decode_topk: ratio, block_size, epb >= 1");
    TORCH_CHECK(score.device() == bt.device() &&
                    score.device() == out.device(),
                "v4_decode_topk: every tensor on one device");
    if (B == 0) return;
    const c10::cuda::CUDAGuard guard(score.device());
    int major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, score.get_device()));
    TORCH_CHECK(major >= 9, "v4_decode_topk: needs sm_90+ (thread-block clusters)");
    auto st = at::cuda::getCurrentCUDAStream();
    const bool f32 = score.scalar_type() == at::kFloat, b32 = bt.scalar_type() == at::kInt;
    if (f32 && b32) launch<float, int32_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else if (f32) launch<float, int64_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else if (b32) launch<__nv_bfloat16, int32_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else launch<__nv_bfloat16, int64_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
}

}  // namespace tnd

#ifdef TND_V4_TOPK_PROTO
#define TND_V4_DTOPK_NS tnd_v4_topk_proto
#else
#define TND_V4_DTOPK_NS tnd_paged
#endif
#define TND_V4_DTOPK_FRAG(ns, m) TORCH_LIBRARY_FRAGMENT(ns, m)
#define TND_V4_DTOPK_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)
TND_V4_DTOPK_FRAG(TND_V4_DTOPK_NS, m) {
    m.def("v4_decode_topk(Tensor score, Tensor? n_vis, Tensor bt, int ratio, int block_size, int epb, "
          "Tensor(a!) out, int cluster, bool pdl) -> ()");
    m.def("v4_decode_topk_clusters(Tensor like, int C) -> int");
}
TND_V4_DTOPK_IMPL(TND_V4_DTOPK_NS, CUDA, m) {
    m.impl("v4_decode_topk", &tnd::v4_decode_topk);
    m.impl("v4_decode_topk_clusters", &tnd::v4_decode_topk_clusters);
}
