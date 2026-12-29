// NCCL leg for EP Phase 0 — bootstrap (oob_bootstrap Trm), counts all-gather
// (counts_a2a Trm), and the capacity-fixed grouped all-to-all (all_to_all Trm).
// See ep_nccl.h for the contracts. No D2H, no per-token host work: every NCCL
// call carries a host-known constant element count and is stream-ordered.

#include "csrc/distributed/ep_nccl.h"
#include "csrc/distributed/rank_id_rendezvous.h"

#ifdef TND_ENABLE_EP

#include "csrc/distributed/nccl_init_config.h"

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
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace tnd {

namespace {

// ncclConfig_t, ncclCommInitRankConfig and ncclInProgress exist from NCCL
// 2.14.0. Before it no call returns in-progress, so -1 (no ncclResult_t value)
// makes the in-progress branch of check_nccl_call dead.
#if defined(NCCL_VERSION_CODE) && defined(NCCL_VERSION) &&                     \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 14, 0)
#define TND_EP_NCCL_HAS_NONBLOCKING 1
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

// A call that takes no communicator (ncclGetUniqueId, ncclGroupStart) never
// returns ncclInProgress.
void nccl_check(ncclResult_t res, const char *what, int32_t rank) {
  if (res != ncclSuccess) {
    throw std::runtime_error(std::string("tnd_ep NCCL rank ") +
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
      "tnd_ep NCCL", what, rank, distributed::kRankIdRendezvousBudget,
      [comm]() { return nccl_comm_state(comm); },
      []() { std::this_thread::yield(); },
      []() { return std::chrono::steady_clock::now(); }, nccl_error_text);
}

size_t nccl_elem_size(ncclDataType_t dtype) {
  switch (dtype) {
  case ncclInt8:
  case ncclUint8:
    return 1;
  case ncclFloat16:
  case ncclBfloat16:
    return 2;
  case ncclInt32:
  case ncclUint32:
  case ncclFloat32:
    return 4;
  case ncclInt64:
  case ncclUint64:
  case ncclFloat64:
    return 8;
  default:
    throw std::runtime_error("tnd_ep: unsupported ncclDataType_t in a2a item");
  }
}

// Bootstrap endpoint: TND_EP_BOOTSTRAP_PORT wins; else MASTER_PORT + 1 (the
// +1 keeps us clear of any c10d TCPStore bound to MASTER_PORT by torchrun);
// else 29501. MASTER_ADDR defaults to 127.0.0.1 (single-node torchrun).
std::string bootstrap_addr() {
  const char *addr = std::getenv("MASTER_ADDR");
  return (addr && addr[0] != '\0') ? std::string(addr) : std::string("127.0.0.1");
}

int32_t bootstrap_port() {
  int32_t port = 29501;
  const char *own = std::getenv("TND_EP_BOOTSTRAP_PORT");
  if (own && own[0] != '\0') {
    port = std::atoi(own);
  } else {
    const char *master = std::getenv("MASTER_PORT");
    if (master && master[0] != '\0') port = std::atoi(master) + 1;
  }
  if (port < 1 || port > 65535) {
    throw std::runtime_error(
        "tnd_ep bootstrap: port " + std::to_string(port) +
        " out of range (TND_EP_BOOTSTRAP_PORT / MASTER_PORT+1)");
  }
  return port;
}

// The id exchange itself (listen, accept, connect, the CHANNEL_SECURITY calls)
// is in rank_id_rendezvous.cpp, in libtnd_paged_core, where a host test runs it.
const distributed::RankIdRendezvous kRendezvous{
    distributed::RankChannel::kEpNcclBoot, "tnd_ep", "tnd_ep NCCL bootstrap", "MASTER_ADDR/TND_EP_BOOTSTRAP_PORT"};

// Builds the communicator in the mode nccl_nonblocking_decision chose.
ncclComm_t init_ep_comm(int32_t world_size, int32_t rank, ncclUniqueId id,
                        bool nonblocking) {
  ncclComm_t comm = nullptr;
  distributed::init_nccl_comm_with_mode(
      nonblocking, "tnd_ep NCCL", rank,
      [&]() -> int {
        return static_cast<int>(ncclCommInitRank(&comm, world_size, id, rank));
      },
      [&]() -> int {
#ifdef TND_EP_NCCL_HAS_NONBLOCKING
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.blocking = 0;
        return static_cast<int>(
            ncclCommInitRankConfig(&comm, world_size, id, rank, &config));
#else
        // nccl_nonblocking_decision refuses this case before init starts.
        throw std::runtime_error(
            "tnd_ep NCCL: non-blocking init needs NCCL >= 2.14.0");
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

ncclComm_t tnd_ep_nccl_init(int32_t world_size, int32_t rank) {
  if (world_size < 1 || rank < 0 || rank >= world_size) {
    throw std::runtime_error(
        "tnd_ep_nccl_init: invalid (world_size=" + std::to_string(world_size) +
        ", rank=" + std::to_string(rank) + ")");
  }
  // Decided once per communicator, before the rendezvous, so an override this
  // NCCL cannot honour fails before any peer waits on it.
  const distributed::NcclNonblockingDecision mode =
      distributed::nccl_nonblocking_decision(std::getenv("TND_NCCL_NONBLOCKING"),
                                             kNcclVersionCode,
                                             /*tp_one_shot=*/false);
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_ep NCCL mode rank %d/%d: %s (%s)\n",
               rank, world_size, mode.nonblocking ? "non-blocking" : "blocking",
               mode.reason.c_str());
  std::fflush(stderr);
  ncclUniqueId id;
  if (rank == 0) {
    nccl_check(ncclGetUniqueId(&id), "ncclGetUniqueId", rank);
  }
  if (world_size > 1) {
    const std::string host = bootstrap_addr();
    const int32_t port = bootstrap_port();
    std::fprintf(stderr,
                 "[TND-ENGAGE][core] tnd_ep bootstrap rank %d/%d: rendezvous "
                 "%s:%d (MASTER_ADDR/MASTER_PORT env, +1 port; "
                 "TND_EP_BOOTSTRAP_PORT overrides)\n",
                 rank, world_size, host.c_str(), port);
    std::fflush(stderr);
    if (rank == 0) {
      distributed::serve_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                                 world_size, rank, host, port);
    } else {
      distributed::fetch_rank_id(kRendezvous, id.internal, NCCL_UNIQUE_ID_BYTES,
                                 host, port, rank);
    }
  }
  ncclComm_t comm = init_ep_comm(world_size, rank, id, mode.nonblocking);
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_ep NCCL communicator LIVE rank %d/%d "
               "(%s OK)\n",
               rank, world_size,
               mode.nonblocking ? "ncclCommInitRankConfig blocking=0"
                                : "ncclCommInitRank");
  std::fflush(stderr);
  return comm;
}

void tnd_ep_nccl_destroy(ncclComm_t comm) noexcept {
  if (comm == nullptr) return;
  const ncclResult_t res = ncclCommDestroy(comm);
  if (res != ncclSuccess) {
    std::fprintf(stderr, "tnd_ep: ncclCommDestroy failed at teardown: %s\n",
                 ncclGetErrorString(res));
    std::fflush(stderr);
  }
}

void tnd_ep_counts_gather(ncclComm_t comm, const int32_t *gather_row,
                          int32_t *gather_all, int32_t row_len,
                          cudaStream_t stream) {
  // Fixed row_len (= N+1) int32 per rank; recv row s = source s's
  // [M, send_counts...] row. world == 1: the gather degenerates to the local
  // copy gather_row -> gather_all[0..row_len).
  nccl_check(comm,
             ncclAllGather(gather_row, gather_all,
                           static_cast<size_t>(row_len), ncclInt32, comm,
                           stream),
             "ncclAllGather(counts)", /*rank=*/-1);
}

void tnd_ep_all_to_all(ncclComm_t comm, int32_t world, int32_t rank,
                       const TndEpA2AItem *items, int32_t n_items,
                       cudaStream_t stream) {
  nccl_check(ncclGroupStart(), "ncclGroupStart", rank);
  for (int32_t it = 0; it < n_items; ++it) {
    const TndEpA2AItem &item = items[it];
    const size_t elt = nccl_elem_size(item.dtype);
    for (int32_t p = 0; p < world; ++p) {
      if (p == rank) continue;
      const void *send_seg =
          static_cast<const char *>(item.send) +
          static_cast<size_t>(p) * item.count_per_peer * elt;
      void *recv_seg = static_cast<char *>(item.recv) +
                       static_cast<size_t>(p) * item.count_per_peer * elt;
      nccl_check(comm,
                 ncclSend(send_seg, item.count_per_peer, item.dtype, p, comm,
                          stream),
                 "ncclSend", rank);
      nccl_check(comm,
                 ncclRecv(recv_seg, item.count_per_peer, item.dtype, p, comm,
                          stream),
                 "ncclRecv", rank);
    }
  }
  nccl_check(comm, ncclGroupEnd(), "ncclGroupEnd", rank);
  // Self segment (p == rank): stream-ordered D2D copy — the entire transfer
  // when world == 1 (the local permute copy; same code path, no branch).
  for (int32_t it = 0; it < n_items; ++it) {
    const TndEpA2AItem &item = items[it];
    const size_t elt = nccl_elem_size(item.dtype);
    const size_t off =
        static_cast<size_t>(rank) * item.count_per_peer * elt;
    const size_t bytes = item.count_per_peer * elt;
    const cudaError_t err = cudaMemcpyAsync(
        static_cast<char *>(item.recv) + off,
        static_cast<const char *>(item.send) + off, bytes,
        cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("tnd_ep a2a self-copy failed: ") +
                               cudaGetErrorString(err));
    }
  }
}

} // namespace tnd

#endif // TND_ENABLE_EP
