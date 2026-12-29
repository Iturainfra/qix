#pragma once

// What `tnd-serve` starts once a plan is resolved, and the supervisor that keeps
// a multi-GPU plan running.
//
// single    exec the rank command in place (one process, the operator's
//           --host/--port).
// ep        GROUPS expert-parallel groups of GROUP_SIZE ranks. Rank r of group
//           g runs on GPU g*GROUP_SIZE+r with --expert-parallel-size,
//           --ep-rank and its group's rendezvous port family. One dead rank
//           takes its group's collectives with it, so ANY exit ends the launch
//           (exit 9) and the router runs with --on-dead fail.
// replicas  GROUP_SIZE independent one-GPU copies, each with its own port
//           family and no EP env. A dead copy is routed around (--on-dead
//           reroute); the launch ends when the router or the last copy exits.
// tp        GROUPS tensor-parallel groups of GROUP_SIZE ranks. Every rank of
//           group g sees the group's GPUs (CUDA_VISIBLE_DEVICES lists them all)
//           and binds GPU r of them, with --tensor-parallel-size, --tp-rank and
//           its group's rendezvous port family. Rank 0 schedules and serves
//           HTTP; ranks 1.. replay its steps (python/tnd/_tp_runner.py). One
//           group: rank 0 binds the operator's --host/--port and no router
//           runs. Two or more: each group's rank 0 is one upstream of the router
//           (--on-dead fail). Any exit ends the launch (exit 9): a group that
//           lost a rank hangs in its next collective. This is what
//           scripts/deb/tnd-serve-tp-launch does for one group, in C++.
// With a router the route key is TND_ROUTE_KEY: session (the default), load
// or pending.
//
// The request path is C++ end to end: tnd-node-router in front, each rank's
// _tnd_server.Server behind it. Ranks bind 127.0.0.1; the router binds the
// operator's --host/--port. Every rank carries TND_AUTOCONFIG_CHILD=1 so it
// never resolves a layout of its own. Each child's output goes to its log file
// and, prefixed with its name, to this process's stderr.

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "csrc/serve_auto/serve_plan.h"

namespace tnd::serve_auto {

// Flags and env vars that mean "the operator, or a launcher, already chose the
// multi-GPU layout". When any is present the layout is left alone.
extern const std::vector<std::string> kLayoutFlags;
extern const std::vector<std::string> kLayoutEnv;

// The value of `--flag V` or `--flag=V` in argv, or nullopt.
std::optional<std::string> flag_value(const std::vector<std::string> &argv, const std::string &flag);
bool has_flag(const std::vector<std::string> &argv, const std::string &flag);

// The flag or env var that already fixes the layout, or nullopt. A world of 1 and a rank of 0
// (`--expert-parallel-size 1`, `TND_EP_WORLD_SIZE=1`, `TND_EP_RANK=0`, the TP twins) fix
// nothing: one process on one GPU is what the profile plans anyway, so the profile still applies.
std::optional<std::string> layout_chosen_by_operator(
    const std::vector<std::string> &argv, const std::function<const char *(const char *)> &getenv_fn);

// Layout env vars set to a world of 1 / a rank of 0 (see above). The process `tnd-serve` starts
// does not inherit them, so neither the EP convoy nor the EP dispatcher wires a world of 1.
std::vector<std::string> trivial_layout_env(const std::function<const char *(const char *)> &getenv_fn);

// argv without --host/--port (either form).
std::vector<std::string> strip_bind_flags(const std::vector<std::string> &argv);

// argv without --ssl-certfile/--ssl-keyfile (either form). TLS ends on the
// public listener only: the router, or the one TP group's rank 0. Ranks behind
// the router stay plain HTTP on 127.0.0.1.
std::vector<std::string> strip_tls_flags(const std::vector<std::string> &argv);

// An operator's `--tensor-parallel-size N` / `--tp N` (N > 1, or `auto` -> 0) on a launch that is
// not already one rank of a group (no --tp-rank, --tp-master-port, TND_TP_RANK, TND_TP_WORLD_SIZE,
// TND_DISTRIBUTED_MANIFEST or TND_AUTOCONFIG_CHILD). tnd-serve starts every rank of such a group
// itself (the `tp` layout). Before 2026-12-16 it exec'd one process with the flag, and that rank 0
// waited for ranks nobody started. nullopt: no such flag, or a bad value (`error` says which).
std::optional<int> operator_tp_group(const std::vector<std::string> &argv,
                                     const std::function<const char *(const char *)> &getenv_fn,
                                     std::string *error);
// argv without --tensor-parallel-size / --tp (either form); the `tp` layout adds its own.
std::vector<std::string> strip_tp_size_flags(const std::vector<std::string> &argv);

// argv plus `--flag value` for each planned arg the operator did not set.
// Each kept operator value is described in `overrides`.
std::vector<std::string> with_plan_args(const std::vector<std::string> &argv,
                                        const std::map<std::string, std::string> &plan_args,
                                        std::vector<std::string> *overrides);

// The names (no "--") of the planned args `with_plan_args` adds to argv, comma-joined: the
// value of TND_AUTOCONFIG_ARGS on every process tnd-serve starts. `tnd.serve` reads it to tell
// a value the plan chose from one the operator set (an operator's --gpu-memory-utilization
// caps the KV pool's growth; the plan's does not:).
std::string added_plan_arg_names(const std::vector<std::string> &argv,
                                 const std::map<std::string, std::string> &plan_args);

struct GroupSpec {
  std::string layout;  // ep | replicas | tp
  int group_size = 1;
  int groups = 1;
  std::string host = "127.0.0.1";
  int port = 8000;
  std::vector<std::string> serve_args;  // bind flags already stripped
  std::vector<std::string> rank_cmd;    // e.g. {"tnd-serve-launch", "--"}
  std::string router;                   // path to tnd-node-router
  std::string log_dir;
  int rank_port = 18000;   // first rank's loopback port
  int master_port = 29500; // first group's (or copy's) rendezvous family
  std::vector<std::string> gpu_ids;
  std::map<std::string, std::string> env;  // the plan's env, on every rank
  std::string route_key = "session";       // session | load | pending
  // --ssl-certfile / --ssl-keyfile: given to the public listener only (the
  // router, or the one TP group's rank 0); both or neither.
  std::string ssl_certfile;
  std::string ssl_keyfile;
};

struct ProcCmd {
  std::string name;
  std::vector<std::string> argv;
  std::map<std::string, std::string> env;
  std::vector<std::string> unset;
  std::string log;
  int port = 0;
};

// Pure: the commands a GroupSpec starts, ranks first. Throws
// std::invalid_argument on a malformed spec, too few GPUs, a port outside 1 to
// 65535 (port_range_error), or an ep route key other than session or load.
std::vector<ProcCmd> rank_commands(const GroupSpec &spec);

// ---- The ports of a group launch ----
//
// A group launch uses three sets of TCP ports:
//   --port             the router's (one TP group: rank 0's), on the operator's --host
//   rank ports         rank_port + i for process i, on 127.0.0.1
//   rendezvous ports   one family per EP or TP group, or per replica copy. Family k starts
//                      at master_port + 10 * k, and that number is the family's MASTER_PORT.
// Nothing listens on MASTER_PORT itself. What listens is at an offset from it, and which
// offsets depends on the layout (bound_rendezvous_offsets, the one place they are kept):
//   +1  EP NCCL bootstrap   csrc/distributed/ep_nccl.cpp          (TND_EP_BOOTSTRAP_PORT)
//   +2  EP convoy           csrc/distributed/convoy_coordinator.cpp (TND_EP_CONVOY_PORT)
//   +3  EP all-to-all       python/tnd/_ep_runner.py              (TND_EP_A2A_PORT)
//   +3  TP NCCL bootstrap   csrc/distributed/tp_nccl.cpp          (TND_TP_NCCL_PORT)
//   +4  TP batch channel    csrc/distributed/tp_batch_channel.cpp (TND_TP_BATCH_PORT)
// (csrc/distributed/rank_bind.h lists the four C++ listeners.) So an EP group binds +1 to
// +3 and a TP group +3 and +4. A replica copy binds none: it runs with no EP or TP world
// (rank_commands unsets TND_EP_WORLD_SIZE, and convoy_env_present needs it), so its family
// is only a number on its command line.
//
// Two rules follow. Every number that reaches a command line or is bound must be a port
// number, 1 to 65535. No two BOUND ports may be the same. Not every rank port is bound
// either: under TP only rank 0 of each group serves HTTP, and with one TP group it binds
// --port. --port counts only when --host is loopback, every interface or a name: the ranks
// and the rendezvous bind 127.0.0.1. Before 2026-12-26 the rank port was `--port + 10000`
// with no check, so `--port 56043` on two GPUs stopped with an error about a variable
// nobody had set.
constexpr int kMaxPort = 65535;
constexpr int kRendezvousStride = 10;     // between two families
constexpr int kRendezvousLastOffset = 4;  // the highest offset any layout binds

// The offsets from its MASTER_PORT that one family of `layout` binds, first to last
// inclusive; `first > last` when it binds none.
struct RendezvousOffsets {
  int first = 1, last = 0;
  bool any() const { return first <= last; }
};
RendezvousOffsets bound_rendezvous_offsets(const std::string &layout);

// A port number, 1 to 65535, read as strtol reads it (leading spaces and one `+` are
// taken, as before 2026-12-26); nullopt for anything else ("", "0", "65536", "80 ", "8000x").
std::optional<int> parse_port(const std::string &s);

struct PortRange {
  long long first = 0, last = 0;  // inclusive; wide enough for a value past 65535
  bool holds(long long p) const { return p >= first && p <= last; }
  bool overlaps(const PortRange &o) const { return first <= o.last && o.first <= last; }
};
// How many rank processes the spec starts, and how many rendezvous families they use.
long long rank_process_count(const GroupSpec &spec);
long long rendezvous_family_count(const GroupSpec &spec);
// "" when the spec has a GPU for every rank process; else "the plan needs N GPU(s); M visible".
std::string gpu_count_error(const GroupSpec &spec);
// False only for a literal address that is neither loopback nor every interface. An
// IPv4-mapped IPv6 address (::ffff:a.b.c.d) counts as loopback whatever a.b.c.d is: a
// dual-stack socket on it can take the IPv4 port, and refusing is the safe answer.
bool public_port_is_on_loopback(const std::string &host);
// From the spec's rank_port and master_port. The two ranges are what must be in 1 to 65535:
// the first rank port to the last one a process binds (a TP rank that serves no HTTP gets a
// number capped at 65535), and the first family's MASTER_PORT to the last family's highest
// bound port. The two lists are what must not be shared: the rank ports that serve HTTP,
// and each family's bound ports (none for replicas).
PortRange rank_port_range(const GroupSpec &spec);
PortRange rendezvous_port_range(const GroupSpec &spec);
std::vector<PortRange> bound_rank_ports(const GroupSpec &spec);
std::vector<PortRange> rendezvous_families(const GroupSpec &spec);
// "" when --port, every rank port and every rendezvous port is in 1 to 65535; else what is not.
std::string port_range_error(const GroupSpec &spec);

struct PortPlan {
  int rank_port = 0;
  int master_port = 0;
  std::vector<std::string> notes;  // one line per port that is not the documented default
  std::string error;               // not empty: nothing was chosen; names the flag or variable
};
// Choose the spec's rank_port and master_port. Reads spec.layout, group_size, groups, host and port.
//   rank_env     TND_SERVE_RANK_PORT, "" when not set
//   master_env   TND_SERVE_MASTER_PORT, else MASTER_PORT, "" when neither is set;
//                master_env_name is the one that was read
// A value the operator set is checked and never changed. It is refused only for what would
// fail at run time: not a port number, a bound port past 65535, or a bound port that is
// also --port or a bound port of the other variable. The error names the variable and what
// fits. A value nobody set is chosen:
//   rank ports   --port + 10000, else --port - 10000, else 18000, 28000, ... 58000
//   rendezvous   29500, else 39500, 49500, 19500, 9500
// taking the first whose whole range (every rank port; +0 to +4 of every family) is in 1024
// to 65535 and that keeps the bound rank ports, --port and +1 to +4 of every family apart.
// A chosen port is held to the wider rule (+1 to +4 for every layout) because it costs
// nothing. The first of each list is what every launch got before 2026-12-26.
PortPlan plan_ports(const GroupSpec &spec, const std::string &rank_env, const std::string &master_env,
                    const std::string &master_env_name = "TND_SERVE_MASTER_PORT");
// False only for one TP group, whose rank 0 binds the public address itself.
bool needs_router(const GroupSpec &spec);
// Indices into `ranks` of the processes that serve HTTP: every rank, or rank 0 of each TP group.
std::vector<size_t> served_ranks(const GroupSpec &spec, const std::vector<ProcCmd> &ranks);
// Throws std::invalid_argument when the spec needs no router (one TP group).
ProcCmd router_command(const GroupSpec &spec, const std::vector<ProcCmd> &ranks);

// What every process tnd-serve starts learns about its layout (python/tnd/layout_config.py).
// A replica copy and a one-GPU server both run an EP world of 1, so the rank cannot tell them
// apart without being told; the per-layout settings (early collect, the host tier's pin policy,
// the share of --expected-sessions one process holds) differ between them.
//   TND_SERVE_LAYOUT      single | replicas | ep
//   TND_SERVE_RANKS       the server processes behind the router that share the clients'
//                         sessions: every rank of every EP group, or every copy; 1 for single
//   TND_SERVE_GPU_FAMILY  the family tnd-serve probed (b300, b200, h200, h100, other)
constexpr const char *kServeLayoutEnv = "TND_SERVE_LAYOUT";
constexpr const char *kServeRanksEnv = "TND_SERVE_RANKS";
constexpr const char *kServeGpuFamilyEnv = "TND_SERVE_GPU_FAMILY";
extern const std::vector<std::string> kServeLayoutEnvNames;

// The three variables above for one process of `layout` among `ranks`.
std::map<std::string, std::string> serve_layout_env(const std::string &layout, int ranks,
                                                    const std::string &gpu_family);

// The router's route key for `layout` ("ep" or "replicas") and the reason it is logged with.
// `env_value` is TND_ROUTE_KEY (null or empty: not set). The value is checked by router_command.
Decision route_key_decision(const std::string &layout, const char *env_value);

// The router's environment variable for the copies' process ids, and the call
// that sets it on the router command once the ranks are started (their pids in
// rank order). With it, the router's start-up gate does not wait for a copy
// whose process has exited; the router answers 503 until every other copy is UP.
constexpr const char *kCopyPidsEnv = "TND_NODE_ROUTER_COPY_PIDS";
void set_copy_pids(ProcCmd &router, const std::vector<int> &pids);

// Open one process's log file (`ProcCmd::log`) for appending and write a start line
// naming the process and the wall-clock time. Returns the fd, or -1.
//
// APPEND, NOT TRUNCATE. A benchmark kit that restarts `tnd-serve` after a dead copy
// reuses TND_SERVE_LOG_DIR. A truncating open cut the earlier life out of every log:
// on 4x B300 (2026-11-24, arm tnd_rep4_fix) the restart left router.log with its 16
// start-up lines and none of the 3,568 "done copy=" lines of the life that crashed,
// and server_copy0.log without the crash.
int open_process_log(const std::string &path, const std::string &name);

// Start the ranks and the router and supervise them until a signal (exit 0) or
// a death the layout cannot survive (exit 9). 2: bad spec or too few GPUs;
// 3: a process could not be started.
int run_group(const GroupSpec &spec);

// Exit codes, shared with tnd_serve_main.cpp.
constexpr int kExitOk = 0;
constexpr int kExitBadArgs = 2;
constexpr int kExitNotStarted = 3;
constexpr int kExitDied = 9;

}  // namespace tnd::serve_auto
