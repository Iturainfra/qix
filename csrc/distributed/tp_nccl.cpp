// NCCL leg for TP Phase 0 — bootstrap (oob_bootstrap Trm) plus the two
// collectives the dense TP layer needs (all_reduce_sum / all_gather Trn).
// See tp_nccl.h for the contracts. Cloned from csrc/distributed/ep_nccl.cpp
// with the grouped a2a and the dtype-size table deleted; the rendezvous is the
// same blocking TCP exchange on its own port family (+3, TND_TP_NCCL_PORT).
// No D2H, no per-token host work: every call carries a host-known constant
// element count and is stream-ordered.

// The header include lives inside the guard (unlike ep_nccl.cpp): with
// TND_ENABLE_TP=OFF this TU is empty rather than a missing-nccl.h error, so an
// accidental add to a non-TP source list fails at link, not at parse.
#ifdef TND_ENABLE_TP

#include "csrc/distributed/tp_nccl.h"
#include "csrc/distributed/nccl_init_config.h"
#include "csrc/distributed/rank_id_rendezvous.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace tnd {

namespace {

// ncclConfig_t, ncclCommInitRankConfig and ncclInProgress exist from NCCL
// 2.14.0. Before it no call returns in-progress, so -1 (no ncclResult_t value)
// makes the in-progress branch of check_nccl_call dead.
#if defined(NCCL_VERSION_CODE) && defined(NCCL_VERSION) &&                     \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0)
#define TND_TP_NCCL_HAS_NONBLOCKING 1
constexpr int kNcclInProgress = static_cast<int>(ncclInProgress);
#else
constexpr int kNcclInProgress = -1;
#endif
#ifdef NCCL_VERSION_CODE
constexpr int kNcclVersionCode = NCCL_VERSION_CODE;
#else
constexpr int kNcclVersionCode = 0;
#endif

std::string nccl_error_text(int code) {
  return ncclGetErrorString(static_cast<ncclResult_t>(code));
}

// ncclCommGetAsyncError's state for `comm`: ncclSuccess, ncclInProgress or an
// error. A failing query returns the query's own error.
int nccl_comm_state(ncclComm_t comm) {
  ncclResult_t state = ncclSuccess;
  const ncclResult_t res = ncclCommGetAsyncError(comm, &state);
  return static_cast<int>(res != ncclSuccess ? res : state);
}

// A call that takes no communicator (ncclGetUniqueId) never returns
// ncclInProgress.
void nccl_check(ncclResult_t res, const char *what, int32_t rank) {
  if (res != ncclSuccess) {
    throw std::runtime_error(std::string("tnd_tp NCCL rank ") +
                             std::to_string(rank) + ": " + what +
                             " failed: " + nccl_error_text(res));
  }
}

// A call on `comm`. A non-blocking communicator can return ncclInProgress from
// any of them (nccl_init_config.h); this waits for the call to finish. The
// bound is the rendezvous budget, UNMEASURED for this use: no run measured how
// long a non-blocking call stays in progress. Blocking: one compare.
void nccl_check(ncclComm_t comm, ncclResult_t res, const char *what,
                int32_t rank) {
  distributed::check_nccl_call(
      static_cast<int>(res), static_cast<int>(ncclSuccess), kNcclInProgress,
      "tnd_tp NCCL", what, rank, distributed::kRankIdRendezvousBudget,
      [comm]() { return nccl_comm_state(comm); },
      []() { std::this_thread::yield(); },
      []() { return std::chrono::steady_clock::now(); }, nccl_error_text);
}

// Bootstrap endpoint: TND_TP_NCCL_PORT wins; else MASTER_PORT + 3 (+1 is the EP
// NCCL bootstrap, +2 the EP convoy, +4 the TP batch channel — the plan's port
// family); else 29503. MASTER_ADDR defaults to 127.0.0.1 (single-node torchrun).
std::string bootstrap_addr() {
  const char *addr = std::getenv("MASTER_ADDR");
  return (addr && addr[0] != '\0') ? std::string(addr) : std::string("127.0.0.1");
}

int32_t bootstrap_port() {
  int32_t port = 29503;
  const char *own = std::getenv("TND_TP_NCCL_PORT");
  if (own && own[0] != '\0') {
    port = std::atoi(own);
  } else {
    const char *master = std::getenv("MASTER_PORT");
    if (master && master[0] != '\0') port = std::atoi(master) + 3;
  }
  if (port < 1 || port > 65535) {
    throw std::runtime_error(
        "tnd_tp bootstrap: port " + std::to_string(port) +
        " out of range (TND_TP_NCCL_PORT / MASTER_PORT+3)");
  }
  return port;
}

// The id exchange itself (listen, accept, connect, the CHANNEL_SECURITY calls)
// is in rank_id_rendezvous.cpp, in libtnd_paged_core, where a host test runs it.
const distributed::RankIdRendezvous kRendezvous{
    distributed::RankChannel::kTpNcclBoot, "tnd_tp", "tnd_tp NCCL bootstrap", "MASTER_ADDR/TND_TP_NCCL_PORT"};

// Builds the communicator in the mode nccl_nonblocking_decision chose.
ncclComm_t init_tp_comm(int32_t world_size, int32_t rank, ncclUniqueId id,
                        bool nonblocking) {
  ncclComm_t comm = nullptr;
  distributed::init_nccl_comm_with_mode(
      nonblocking, "tnd_tp NCCL", rank,
      [&]() -> int {
        return static_cast<int>(ncclCommInitRank(&comm, world_size, id, rank));
      },
      [&]() -> int {
#ifdef TND_TP_NCCL_HAS_NONBLOCKING
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.blocking = 0;
        return static_cast<int>(
            ncclCommInitRankConfig(&comm, world_size, id, rank, &config));
#else
        // nccl_nonblocking_decision refuses this case before init starts.
        throw std::runtime_error(
            "tnd_tp NCCL: non-blocking init needs NCCL >= 2.14.0");
#endif
      },
      [&]() -> int {
        return comm == nullptr ? static_cast<int>(ncclInternalError)
                               : nccl_comm_state(comm);
      },
      [&]() {
        if (comm != nullptr) {
          (void)ncclCommAbort(comm);
          comm = nullptr;
        }
      },
      static_cast<int>(ncclSuccess), kNcclInProgress,
      distributed::kRankIdRendezvousBudget,
      distributed::kNcclAsyncInitPollInterval,
      [](std::chrono::milliseconds d) { std::this_thread::sleep_for(d); },
      []() { return std::chrono::steady_clock::now(); }, nccl_error_text);
  return comm;
}

} // namespace

ncclComm_t tnd_tp_nccl_init(int32_t world_size, int32_t rank) {
  // world_size == 1 is a caller bug here: the degenerate group must not build a
  // communicator at all (tp_group.h returns before this call).
  if (world_size < 2 || rank < 0 || rank >= world_size) {
    throw std::runtime_error(
        "tnd_tp_nccl_init: invalid (world_size=" + std::to_string(world_size) +
        ", rank=" + std::to_string(rank) +
        "); world_size == 1 must never reach the NCCL init edge");
  }
  // Decided once per communicator, before the rendezvous, so an override this
  // NCCL cannot honour fails before any peer waits on it.
  const distributed::NcclNonblockingDecision mode =
      distributed::nccl_nonblocking_decision(
          std::getenv("TND_NCCL_NONBLOCKING"), kNcclVersionCode,
          distributed::tp_one_shot_env_on(std::getenv("TND_TP_ONE_SHOT")));
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp NCCL mode rank %d/%d: %s (%s)\n",
               rank, world_size, mode.nonblocking ? "non-blocking" : "blocking",
               mode.reason.c_str());
  std::fflush(stderr);
  ncclUniqueId id;
  if (rank == 0) {
    nccl_check(ncclGetUniqueId(&id), "ncclGetUniqueId", rank);
  }
  const std::string host = bootstrap_addr();
  const int32_t port = bootstrap_port();
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp bootstrap rank %d/%d: rendezvous "
               "%s:%d (MASTER_ADDR/MASTER_PORT env, +3 port; TND_TP_NCCL_PORT "
               "overrides)\n",
               rank, world_size, host.c_str(), port);
  std::fflush(stderr);
  if (rank == 0) {
    distributed::serve_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                               world_size, rank, host, port);
  } else {
    distributed::fetch_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                               host, port, rank);
  }
  ncclComm_t comm = init_tp_comm(world_size, rank, id, mode.nonblocking);
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp NCCL communicator LIVE rank %d/%d "
               "(%s OK)\n",
               rank, world_size,
               mode.nonblocking ? "ncclCommInitRankConfig blocking=0"
                                : "ncclCommInitRank");
  std::fflush(stderr);
  return comm;
}

void tnd_tp_nccl_destroy(ncclComm_t comm) noexcept {
  if (comm == nullptr) return;
  const ncclResult_t res = ncclCommDestroy(comm);
  if (res != ncclSuccess) {
    std::fprintf(stderr, "tnd_tp: ncclCommDestroy failed at teardown: %s\n",
                 ncclGetErrorString(res));
    std::fflush(stderr);
  }
}

void tnd_tp_all_reduce_sum(ncclComm_t comm, const void *send, void *recv,
                           size_t count, ncclDataType_t dtype, int32_t rank,
                           cudaStream_t stream) {
  nccl_check(comm,
             ncclAllReduce(send, recv, count, dtype, ncclSum, comm, stream),
             "ncclAllReduce(sum)", rank);
}

void tnd_tp_reduce_scatter_sum(ncclComm_t comm, const void *send, void *recv,
                               size_t count_per_rank, ncclDataType_t dtype,
                               int32_t rank, cudaStream_t stream) {
  nccl_check(comm,
             ncclReduceScatter(send, recv, count_per_rank, dtype, ncclSum, comm,
                               stream),
             "ncclReduceScatter(sum)", rank);
}

void tnd_tp_all_gather(ncclComm_t comm, const void *send, void *recv,
                       size_t count_per_rank, ncclDataType_t dtype,
                       int32_t rank, cudaStream_t stream) {
  nccl_check(
      comm, ncclAllGather(send, recv, count_per_rank, dtype, comm, stream),
      "ncclAllGather(logits)", rank);
}

} // namespace tnd

#endif // TND_ENABLE_TP
