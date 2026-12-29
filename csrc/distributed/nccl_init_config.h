// Blocking or non-blocking NCCL communicators for tnd_ep and tnd_tp.
// Pure C++17 (no CUDA, no NCCL, no torch), so the host test binary
// tnd_paged_core_tests runs the decision, the version gate and the status
// handling that csrc/distributed/ep_nccl.cpp and tp_nccl.cpp share.
//
// A non-blocking communicator is one built with ncclCommInitRankConfig and
// config.blocking = 0 (NCCL >= 2.14.0). NCCL keeps that mode for the
// communicator's whole life: no call changes config.blocking after creation.
// So every later call except ncclCommDestroy and ncclCommAbort can return
// ncclInProgress: the collectives, ncclGroupEnd, ncclCommFinalize. The call
// sites in ep_nccl.cpp and tp_nccl.cpp settle that status with check_nccl_call
// below; a blocking communicator never returns it, so there the check costs one
// compare.
//
// One call site does not: the TP one-shot all-reduce (tp_one_shot.cu) gathers
// its IPC handles with a direct ncclAllGather on the TP communicator. It treats
// ncclInProgress as an error and frees buffers the gather may still use. So
// nccl_nonblocking_decision refuses non-blocking together with
// TND_TP_ONE_SHOT=1.

#ifndef TND_DISTRIBUTED_NCCL_INIT_CONFIG_H
#define TND_DISTRIBUTED_NCCL_INIT_CONFIG_H

#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tnd::distributed {

// NCCL_VERSION(2, 14, 0) in NCCL 2.9+ encoding (major*10000 + minor*100 + patch):
// the first release with ncclCommInitRankConfig and ncclConfig_t::blocking.
// Protocol constant (NCCL API floor), not a tuning value.
inline constexpr int kMinNcclNonblockingVersion = 21400;

// Sleep between two ncclCommGetAsyncError polls while a non-blocking init
// finishes. Init runs once per process, so this adds at most 1 ms to start-up.
// UNMEASURED: no run measured how long a non-blocking init stays in progress.
inline constexpr std::chrono::milliseconds kNcclAsyncInitPollInterval{1};

inline constexpr bool nccl_nonblocking_supported(int nccl_version_code) noexcept {
  return nccl_version_code >= kMinNcclNonblockingVersion;
}

// Whether the TP one-shot all-reduce is on, from TND_TP_ONE_SHOT's value:
// exactly "1". The same rule as TpGroupTorch::init_one_shot_
// (csrc/distributed/tp_group.h), which reads the variable itself; change both
// together.
inline bool tp_one_shot_env_on(const char *env_val) noexcept {
  return env_val != nullptr && std::strcmp(env_val, "1") == 0;
}

// What nccl_nonblocking_decision chose, and why. Logged once per communicator.
struct NcclNonblockingDecision {
  bool nonblocking = false;
  std::string reason;
};

// Decides whether a tnd_ep / tnd_tp communicator is built non-blocking, with the
// reason. Same shape as python/tnd/config.py:expert_act_fp8_decision.
//   1. `env_val` is TND_NCCL_NONBLOCKING, read once at communicator init.
//      Set and non-empty: "1" is on, any other value off (explicit A/B
//      override). On with an NCCL older than 2.14.0 throws: that NCCL has no
//      config.blocking, and a silent fallback would hide the override. On with
//      `tp_one_shot` (the communicator also serves tp_one_shot.cu, see the top
//      of this file) throws too. The EP communicator passes false.
//   2. Unset or empty: off, develop's blocking ncclCommInitRank.
//      UNMEASURED: no run compares blocking and non-blocking init.
inline NcclNonblockingDecision nccl_nonblocking_decision(const char *env_val,
                                                         int nccl_version_code,
                                                         bool tp_one_shot) {
  if (env_val != nullptr && env_val[0] != '\0') {
    const bool on = std::strcmp(env_val, "1") == 0;
    if (on && !nccl_nonblocking_supported(nccl_version_code)) {
      throw std::runtime_error(
          "TND_NCCL_NONBLOCKING=1 requires NCCL >= 2.14.0 "
          "(ncclCommInitRankConfig, config.blocking=0); this build has NCCL "
          "version code " +
          std::to_string(nccl_version_code));
    }
    if (on && tp_one_shot) {
      throw std::runtime_error(
          "TND_NCCL_NONBLOCKING=1 cannot be used with TND_TP_ONE_SHOT=1: the "
          "one-shot all-reduce (csrc/distributed/tp_one_shot.cu) treats "
          "ncclInProgress from its ncclAllGather as an error and frees buffers "
          "NCCL may still use. Unset one of the two.");
    }
    return {on, std::string("TND_NCCL_NONBLOCKING=") + env_val +
                    " (explicit A/B override)"};
  }
  return {false,
          "auto: blocking ncclCommInitRank. UNMEASURED: a multi-GPU A/B of "
          "start-up time and decode step latency with config.blocking=0 "
          "would flip it"};
}

enum class NcclAsyncStatus {
  kSuccess,
  kError,
  kTimeout,
};

struct NcclPollResult {
  NcclAsyncStatus status = NcclAsyncStatus::kSuccess;
  int last_code = 0;
  int polls = 0;
};

// Waits until a call that returned `initial_code` leaves `in_progress_code`.
// `get_async_error` returns ncclCommGetAsyncError's state for the
// communicator. Stops at `budget`; `sleep_fn(poll_interval)` runs between polls.
template <typename GetAsyncErrorFn, typename SleepFn, typename NowFn>
NcclPollResult poll_nccl_in_progress(
    int initial_code, int success_code, int in_progress_code,
    std::chrono::milliseconds budget, std::chrono::milliseconds poll_interval,
    GetAsyncErrorFn &&get_async_error, SleepFn &&sleep_fn, NowFn &&now_fn) {
  if (initial_code == success_code) {
    return {NcclAsyncStatus::kSuccess, success_code, 0};
  }
  if (initial_code != in_progress_code) {
    return {NcclAsyncStatus::kError, initial_code, 0};
  }
  const auto deadline = now_fn() + budget;
  int polls = 0;
  for (;;) {
    ++polls;
    const int code = get_async_error();
    if (code == success_code) {
      return {NcclAsyncStatus::kSuccess, code, polls};
    }
    if (code != in_progress_code) {
      return {NcclAsyncStatus::kError, code, polls};
    }
    if (now_fn() >= deadline) {
      return {NcclAsyncStatus::kTimeout, code, polls};
    }
    sleep_fn(poll_interval);
  }
}

// Checks one NCCL call made after init. `res` is its return code. Success
// returns at once. On a non-blocking communicator, in_progress_code makes it
// poll `get_async_error`, calling `yield_fn()` between polls (a host thread
// yield, no CUDA call, no stream sync), until the call finishes or `budget`
// ends. Throws std::runtime_error on an error code or a timeout. The message
// strings are built only on failure.
template <typename GetAsyncErrorFn, typename YieldFn, typename NowFn,
          typename FormatErrFn>
void check_nccl_call(int res, int success_code, int in_progress_code,
                     const char *tag, const char *what, int32_t rank,
                     std::chrono::milliseconds budget,
                     GetAsyncErrorFn &&get_async_error, YieldFn &&yield_fn,
                     NowFn &&now_fn, FormatErrFn &&format_err) {
  if (res == success_code) return;
  const NcclPollResult poll = poll_nccl_in_progress(
      res, success_code, in_progress_code, budget,
      std::chrono::milliseconds(0), get_async_error,
      [&](std::chrono::milliseconds) { yield_fn(); }, now_fn);
  if (poll.status == NcclAsyncStatus::kSuccess) return;
  const std::string prefix =
      std::string(tag) + " rank " + std::to_string(rank) + ": " + what;
  if (poll.status == NcclAsyncStatus::kTimeout) {
    throw std::runtime_error(prefix + " still in progress after " +
                             std::to_string(budget.count()) + " ms (" +
                             std::to_string(poll.polls) +
                             " polls, non-blocking communicator)");
  }
  throw std::runtime_error(prefix + " failed: " + format_err(poll.last_code));
}

// Builds the communicator in the mode `nonblocking` names (the
// nccl_nonblocking_decision value). Returns `nonblocking`.
// Blocking: one init_blocking() call (ncclCommInitRank).
// Non-blocking: init_nonblocking() (ncclCommInitRankConfig, blocking=0), then
// polls until the handshake finishes, so later CUDA graph capture never
// overlaps an unfinished init. Calls abort_comm() and throws
// std::runtime_error on an error or after `budget`.
template <typename InitBlockingFn, typename InitNonblockingFn,
          typename GetAsyncErrorFn, typename AbortCommFn, typename SleepFn,
          typename NowFn, typename FormatErrFn>
bool init_nccl_comm_with_mode(
    bool nonblocking, const char *tag, int32_t rank,
    InitBlockingFn &&init_blocking, InitNonblockingFn &&init_nonblocking,
    GetAsyncErrorFn &&get_async_error, AbortCommFn &&abort_comm,
    int success_code, int in_progress_code,
    std::chrono::milliseconds budget, std::chrono::milliseconds poll_interval,
    SleepFn &&sleep_fn, NowFn &&now_fn, FormatErrFn &&format_err) {
  const std::string prefix = std::string(tag) + " rank " + std::to_string(rank);
  if (!nonblocking) {
    const int res = init_blocking();
    if (res != success_code) {
      throw std::runtime_error(prefix + ": ncclCommInitRank failed: " +
                               format_err(res));
    }
    return false;
  }
  const int res = init_nonblocking();
  const NcclPollResult poll = poll_nccl_in_progress(
      res, success_code, in_progress_code, budget, poll_interval,
      get_async_error, sleep_fn, now_fn);
  if (poll.status == NcclAsyncStatus::kSuccess) {
    return true;
  }
  abort_comm();
  if (poll.status == NcclAsyncStatus::kTimeout) {
    throw std::runtime_error(
        prefix + ": ncclCommInitRankConfig(blocking=0) timed out after " +
        std::to_string(budget.count()) + " ms (" + std::to_string(poll.polls) +
        " polls)");
  }
  throw std::runtime_error(prefix +
                           ": ncclCommInitRankConfig(blocking=0) failed: " +
                           format_err(poll.last_code));
}

} // namespace tnd::distributed

#endif // TND_DISTRIBUTED_NCCL_INIT_CONFIG_H
