// The address a rank-0 listener binds (csrc/distributed/rank_bind.h).
// CPU-only: binds port 0 sockets and reads the bound address back.

#include "csrc/distributed/nccl_init_config.h"
#include "csrc/distributed/rank_bind.h"

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Bind a fresh socket through the helper and return the address it holds.
std::string bound_addr(const std::string &master_addr, std::string *reported) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  const int rc = tnd::distributed::bind_rank_listener(fd, master_addr, 0,
                                                      "test", reported);
  EXPECT_EQ(rc, 0) << "bind failed for MASTER_ADDR '" << master_addr << "'";
  sockaddr_in got{};
  socklen_t len = sizeof(got);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&got), &len);
  ::close(fd);
  char buf[INET_ADDRSTRLEN] = {0};
  inet_ntop(AF_INET, &got.sin_addr, buf, sizeof(buf));
  return buf;
}

} // namespace

// The single-node default: no MASTER_ADDR binds loopback, not every interface.
TEST(RankBind, EmptyMasterAddrBindsLoopback) {
  std::string reported;
  EXPECT_EQ(bound_addr("", &reported), "127.0.0.1");
  EXPECT_EQ(reported, "127.0.0.1");
  EXPECT_EQ(bound_addr("127.0.0.1", &reported), "127.0.0.1");
  EXPECT_EQ(bound_addr("localhost", &reported), "127.0.0.1");
}

// Asked for by name, every interface is still available; a MASTER_ADDR that is
// not an address of this host (NAT, TEST-NET-1 here) keeps the old bind.
TEST(RankBind, ExplicitAnyAndForeignAddressBindEveryInterface) {
  std::string reported;
  EXPECT_EQ(bound_addr("0.0.0.0", &reported), "0.0.0.0");
  EXPECT_EQ(reported, "0.0.0.0");
  EXPECT_EQ(bound_addr("192.0.2.1", &reported), "0.0.0.0");
  EXPECT_EQ(reported, "0.0.0.0");
}

// A MASTER_ADDR that does not resolve stops start-up: the bind fails and no
// socket is left listening on every interface (since 2026-11-26).
// `.invalid` never resolves (RFC 6761).
TEST(RankBind, UnresolvableMasterAddrFailsTheBind) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  std::string reported;
  errno = 0;
  EXPECT_EQ(tnd::distributed::bind_rank_listener(fd, "tnd-no-such-host.invalid", 0,
                                                 "test", &reported), -1);
  EXPECT_EQ(errno, EDESTADDRREQ);
  EXPECT_EQ(reported, "tnd-no-such-host.invalid");
  sockaddr_in got{};
  socklen_t len = sizeof(got);
  ASSERT_EQ(::getsockname(fd, reinterpret_cast<sockaddr *>(&got), &len), 0);
  EXPECT_EQ(got.sin_port, 0) << "the socket was bound";
  ::close(fd);
}

// The literal forms never reach the resolver.
TEST(RankBind, OnlyTheWrittenAnyAddressSelectsEveryInterface) {
  using tnd::distributed::RankBindTarget;
  in_addr a{};
  std::string note;
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("0.0.0.0", &a, &note), RankBindTarget::kAny);
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("127.0.1.1", &a, &note), RankBindTarget::kAddress);
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("tnd-no-such-host.invalid", &a, &note),
            RankBindTarget::kUnresolved);
  EXPECT_NE(note.find("does not resolve"), std::string::npos);
}

namespace {

in_addr ipv4(const char *text) {
  in_addr a{};
  inet_pton(AF_INET, text, &a);
  return a;
}

// Debian and Ubuntu: /etc/hosts maps the host name to 127.0.1.1 and nothing else.
int resolve_debian_hostname(const char *, std::vector<in_addr> *out) {
  out->push_back(ipv4("127.0.1.1"));
  return 0;
}

// A name with a loopback entry first and an interface address second.
int resolve_loopback_then_interface(const char *, std::vector<in_addr> *out) {
  out->push_back(ipv4("127.0.1.1"));
  out->push_back(ipv4("10.1.2.3"));
  return 0;
}

} // namespace

// A host name that resolves only to loopback on rank 0 stops start-up. Bound
// to loopback, a multi-host group would start and its peers would be refused
// until their 180 s deadline (review of PR #1030, 2026-11-26). The resolver is
// injected, so the host-name branch runs on any machine.
TEST(RankBind, HostNameThatResolvesOnlyToLoopbackStopsStartUp) {
  using tnd::distributed::RankBindTarget;
  in_addr a{};
  std::string note;
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("node0", &a, &note, resolve_debian_hostname),
            RankBindTarget::kUnresolved);
  EXPECT_NE(note.find("resolves only to the loopback address 127.0.1.1"), std::string::npos)
      << note;
  EXPECT_NE(note.find("MASTER_ADDR=127.0.0.1"), std::string::npos) << note;

  // The same name with an interface address binds that address, not loopback.
  note.clear();
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("node0", &a, &note, resolve_loopback_then_interface),
            RankBindTarget::kAddress);
  EXPECT_EQ(a.s_addr, ipv4("10.1.2.3").s_addr);
  EXPECT_TRUE(note.empty()) << note;

  // A loopback name keeps its loopback address: the single-node default.
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4("localhost", &a, &note, resolve_debian_hostname),
            RankBindTarget::kAddress);
  EXPECT_EQ(a.s_addr, ipv4("127.0.1.1").s_addr);
}

namespace {

int resolve_interface_then_loopback(const char *, std::vector<in_addr> *out) {
  out->push_back(ipv4("10.1.2.3"));
  out->push_back(ipv4("127.0.1.1"));
  return 0;
}

// Two DNS A records, in the two orders two hosts can see them.
int resolve_two_interfaces(const char *, std::vector<in_addr> *out) {
  out->push_back(ipv4("192.168.7.9"));
  out->push_back(ipv4("10.1.2.3"));
  return 0;
}
int resolve_two_interfaces_reversed(const char *, std::vector<in_addr> *out) {
  out->push_back(ipv4("10.1.2.3"));
  out->push_back(ipv4("192.168.7.9"));
  return 0;
}

// The address a convoy or TP-batch peer dials for `name`, given the list its
// resolver returned (a hand-built getaddrinfo chain).
std::string dialed(const std::string &name, tnd::distributed::RankResolver resolve) {
  std::vector<in_addr> addrs;
  resolve(name.c_str(), &addrs);
  std::vector<sockaddr_in> sins(addrs.size());
  std::vector<addrinfo> chain(addrs.size());
  for (size_t i = 0; i < addrs.size(); ++i) {
    sins[i].sin_family = AF_INET;
    sins[i].sin_port = htons(29504);
    sins[i].sin_addr = addrs[i];
    chain[i] = addrinfo{};
    chain[i].ai_family = AF_INET;
    chain[i].ai_addr = reinterpret_cast<sockaddr *>(&sins[i]);
    chain[i].ai_next = i + 1 < addrs.size() ? &chain[i + 1] : nullptr;
  }
  sockaddr_in out{};
  EXPECT_TRUE(tnd::distributed::rank_dial_ipv4(name, chain.empty() ? nullptr : chain.data(), &out));
  EXPECT_EQ(out.sin_port, htons(29504));
  char buf[INET_ADDRSTRLEN] = {0};
  inet_ntop(AF_INET, &out.sin_addr, buf, sizeof(buf));
  return buf;
}

std::string bound(const std::string &name, tnd::distributed::RankResolver resolve,
                  std::string *note) {
  in_addr a{};
  note->clear();
  EXPECT_EQ(tnd::distributed::rank_bind_ipv4(name, &a, note, resolve),
            tnd::distributed::RankBindTarget::kAddress);
  char buf[INET_ADDRSTRLEN] = {0};
  inet_ntop(AF_INET, &a, buf, sizeof(buf));
  return buf;
}

} // namespace

// A name with more than one IPv4 address: the convoy and TP-batch peers dial
// the address rank 0 binds, in every resolver order (third review of PR #1030,
// 2026-11-27). Before, rank 0 bound 10.1.2.3 and the peers dialed the first
// address, 127.0.1.1, and were refused.
TEST(RankBind, ThePeerDialsTheAddressRankZeroBinds) {
  std::string note;
  EXPECT_EQ(bound("node0", resolve_loopback_then_interface, &note), "10.1.2.3");
  EXPECT_EQ(dialed("node0", resolve_loopback_then_interface), "10.1.2.3");
  EXPECT_EQ(dialed("node0", resolve_interface_then_loopback), "10.1.2.3");

  // Two interface addresses: one pick whatever the order, and rank 0 says so.
  EXPECT_EQ(bound("node0", resolve_two_interfaces, &note), "10.1.2.3");
  EXPECT_NE(note.find("has 2 non-loopback IPv4 addresses"), std::string::npos) << note;
  EXPECT_NE(note.find("10.1.2.3"), std::string::npos) << note;
  EXPECT_EQ(bound("node0", resolve_two_interfaces_reversed, &note), "10.1.2.3");
  EXPECT_EQ(dialed("node0", resolve_two_interfaces), "10.1.2.3");
  EXPECT_EQ(dialed("node0", resolve_two_interfaces_reversed), "10.1.2.3");

  // A peer on another host whose own hosts file maps the name to loopback
  // only has no pick: it dials the first address, as before.
  EXPECT_EQ(dialed("node0", resolve_debian_hostname), "127.0.1.1");
  // A loopback name: bind and dial both take the first address.
  EXPECT_EQ(bound("localhost", resolve_debian_hostname, &note), "127.0.1.1");
  EXPECT_EQ(dialed("localhost", resolve_debian_hostname), "127.0.1.1");
}

// Blocking or non-blocking NCCL communicators
// csrc/distributed/nccl_init_config.h). CPU-only: no CUDA or NCCL headers.
namespace {

constexpr int kFakeSuccess = 0;
constexpr int kFakeInProgress = 7;
constexpr int kFakeError = 3;
constexpr int kNccl2_28 = 22803;
constexpr int kNccl2_13 = 21309;

std::string fake_err(int code) {
  return "code=" + std::to_string(code);
}

} // namespace

// Unset keeps develop's blocking init with an UNMEASURED reason; only a set
// variable changes it, and its reason says it is an explicit A/B override.
TEST(NcclInitConfig, DecisionKeepsBlockingUnlessExplicitlyOverridden) {
  using tnd::distributed::nccl_nonblocking_decision;
  using tnd::distributed::nccl_nonblocking_supported;
  for (const char *unset : {static_cast<const char *>(nullptr), ""}) {
    const auto d = nccl_nonblocking_decision(unset, kNccl2_28, false);
    EXPECT_FALSE(d.nonblocking);
    EXPECT_NE(d.reason.find("UNMEASURED"), std::string::npos) << d.reason;
  }
  for (const char *off : {"0", "true", " 1", "1 ", "2"}) {
    const auto d = nccl_nonblocking_decision(off, kNccl2_28, false);
    EXPECT_FALSE(d.nonblocking) << off;
    EXPECT_NE(d.reason.find("explicit A/B override"), std::string::npos);
  }
  const auto on = nccl_nonblocking_decision("1", kNccl2_28, false);
  EXPECT_TRUE(on.nonblocking);
  EXPECT_EQ(on.reason, "TND_NCCL_NONBLOCKING=1 (explicit A/B override)");

  // An NCCL without config.blocking refuses the override instead of ignoring it.
  try {
    (void)nccl_nonblocking_decision("1", kNccl2_13, false);
    FAIL() << "expected std::runtime_error for NCCL < 2.14.0";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("2.14.0"), std::string::npos);
  }
  EXPECT_FALSE(nccl_nonblocking_decision("0", kNccl2_13, false).nonblocking);
  EXPECT_FALSE(nccl_nonblocking_supported(kNccl2_13));
  EXPECT_TRUE(nccl_nonblocking_supported(21400));
}

// The one-shot path's ncclAllGather does not wait out ncclInProgress, so the two
// overrides together stop the start. Either one alone starts as before.
TEST(NcclInitConfig, NonblockingRefusesTheTpOneShotPath) {
  using tnd::distributed::nccl_nonblocking_decision;
  using tnd::distributed::tp_one_shot_env_on;
  try {
    (void)nccl_nonblocking_decision("1", kNccl2_28, tp_one_shot_env_on("1"));
    FAIL() << "expected std::runtime_error for non-blocking with one-shot";
  } catch (const std::runtime_error &e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("TND_NCCL_NONBLOCKING=1"), std::string::npos) << what;
    EXPECT_NE(what.find("TND_TP_ONE_SHOT=1"), std::string::npos) << what;
  }
  for (const char *off : {static_cast<const char *>(nullptr), "", "0", "true"}) {
    EXPECT_TRUE(
        nccl_nonblocking_decision("1", kNccl2_28, tp_one_shot_env_on(off))
            .nonblocking);
  }
  EXPECT_FALSE(nccl_nonblocking_decision(nullptr, kNccl2_28, true).nonblocking);
  EXPECT_FALSE(nccl_nonblocking_decision("0", kNccl2_28, true).nonblocking);
}

TEST(NcclInitConfig, DefaultModeCallsBlockingInitOnly) {
  int blocking_calls = 0;
  int nonblocking_calls = 0;
  int poll_calls = 0;
  int abort_calls = 0;
  auto now = std::chrono::steady_clock::time_point{};
  const bool used = tnd::distributed::init_nccl_comm_with_mode(
      /*nonblocking=*/false, "tnd_ep NCCL", /*rank=*/0,
      [&]() {
        ++blocking_calls;
        return kFakeSuccess;
      },
      [&]() {
        ++nonblocking_calls;
        return kFakeSuccess;
      },
      [&]() {
        ++poll_calls;
        return kFakeSuccess;
      },
      [&]() { ++abort_calls; },
      kFakeSuccess, kFakeInProgress, std::chrono::milliseconds(10),
      std::chrono::milliseconds(1),
      [&](std::chrono::milliseconds d) { now += d; },
      [&]() { return now; }, fake_err);
  EXPECT_FALSE(used);
  EXPECT_EQ(blocking_calls, 1);
  EXPECT_EQ(nonblocking_calls, 0);
  EXPECT_EQ(poll_calls, 0);
  EXPECT_EQ(abort_calls, 0);

  EXPECT_THROW(
      tnd::distributed::init_nccl_comm_with_mode(
          /*nonblocking=*/false, "tnd_tp NCCL", /*rank=*/1,
          [&]() { return kFakeError; },
          [&]() { return kFakeSuccess; },
          [&]() { return kFakeSuccess; },
          [&]() { ++abort_calls; },
          kFakeSuccess, kFakeInProgress, std::chrono::milliseconds(10),
          std::chrono::milliseconds(1),
          [&](std::chrono::milliseconds d) { now += d; },
          [&]() { return now; }, fake_err),
      std::runtime_error);
  EXPECT_EQ(abort_calls, 0);
}

TEST(NcclInitConfig, NonblockingInitPollsUntilSuccessAbortsOnErrorAndTimeout) {
  auto now = std::chrono::steady_clock::time_point{};
  int poll_calls = 0;
  int sleep_calls = 0;
  int abort_calls = 0;
  const auto sleep = [&](std::chrono::milliseconds d) {
    ++sleep_calls;
    now += d;
  };
  const auto clock = [&]() { return now; };

  // In progress twice, then done: three polls, two sleeps, no abort.
  const bool used = tnd::distributed::init_nccl_comm_with_mode(
      /*nonblocking=*/true, "tnd_ep NCCL", /*rank=*/2,
      [&]() { return kFakeError; }, [&]() { return kFakeInProgress; },
      [&]() {
        ++poll_calls;
        return poll_calls < 3 ? kFakeInProgress : kFakeSuccess;
      },
      [&]() { ++abort_calls; }, kFakeSuccess, kFakeInProgress,
      std::chrono::milliseconds(10), std::chrono::milliseconds(1), sleep,
      clock, fake_err);
  EXPECT_TRUE(used);
  EXPECT_EQ(poll_calls, 3);
  EXPECT_EQ(sleep_calls, 2);
  EXPECT_EQ(abort_calls, 0);

  // An async error stops polling, aborts the communicator and throws.
  poll_calls = 0;
  try {
    (void)tnd::distributed::init_nccl_comm_with_mode(
        /*nonblocking=*/true, "tnd_tp NCCL", /*rank=*/1,
        [&]() { return kFakeSuccess; }, [&]() { return kFakeInProgress; },
        [&]() {
          ++poll_calls;
          return poll_calls == 2 ? kFakeError : kFakeInProgress;
        },
        [&]() { ++abort_calls; }, kFakeSuccess, kFakeInProgress,
        std::chrono::milliseconds(10), std::chrono::milliseconds(1), sleep,
        clock, fake_err);
    FAIL() << "expected std::runtime_error for an async error";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("code=3"), std::string::npos);
  }
  EXPECT_EQ(poll_calls, 2);
  EXPECT_EQ(abort_calls, 1);

  // Still in progress at the budget: abort and throw.
  abort_calls = 0;
  poll_calls = 0;
  now = std::chrono::steady_clock::time_point{};
  try {
    (void)tnd::distributed::init_nccl_comm_with_mode(
        /*nonblocking=*/true, "tnd_ep NCCL", /*rank=*/3,
        [&]() { return kFakeSuccess; }, [&]() { return kFakeInProgress; },
        [&]() {
          ++poll_calls;
          return kFakeInProgress;
        },
        [&]() { ++abort_calls; }, kFakeSuccess, kFakeInProgress,
        std::chrono::milliseconds(3), std::chrono::milliseconds(2), sleep,
        clock, fake_err);
    FAIL() << "expected std::runtime_error for a timeout";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("timed out"), std::string::npos);
  }
  EXPECT_EQ(poll_calls, 3);
  EXPECT_EQ(abort_calls, 1);
}

// After init a non-blocking communicator stays non-blocking, so a collective or
// ncclGroupEnd can return in-progress. check_nccl_call waits for it instead of
// throwing; success costs no poll.
TEST(NcclInitConfig, LaterCallInProgressIsSettledOrThrows) {
  using tnd::distributed::check_nccl_call;
  auto now = std::chrono::steady_clock::time_point{};
  int polls = 0;
  int yields = 0;
  const auto clock = [&]() { return now; };
  const auto yield = [&]() {
    ++yields;
    now += std::chrono::milliseconds(1);
  };

  check_nccl_call(kFakeSuccess, kFakeSuccess, kFakeInProgress, "tnd_tp NCCL",
                  "ncclAllReduce(sum)", 0, std::chrono::milliseconds(10),
                  [&]() {
                    ++polls;
                    return kFakeError;
                  },
                  yield, clock, fake_err);
  EXPECT_EQ(polls, 0);
  EXPECT_EQ(yields, 0);

  check_nccl_call(kFakeInProgress, kFakeSuccess, kFakeInProgress, "tnd_ep NCCL",
                  "ncclGroupEnd", 1, std::chrono::milliseconds(10),
                  [&]() {
                    ++polls;
                    return polls < 4 ? kFakeInProgress : kFakeSuccess;
                  },
                  yield, clock, fake_err);
  EXPECT_EQ(polls, 4);
  EXPECT_EQ(yields, 3);

  try {
    check_nccl_call(kFakeError, kFakeSuccess, kFakeInProgress, "tnd_tp NCCL",
                    "ncclAllGather(logits)", 2, std::chrono::milliseconds(10),
                    [&]() { return kFakeSuccess; }, yield, clock, fake_err);
    FAIL() << "expected std::runtime_error for an error code";
  } catch (const std::runtime_error &e) {
    EXPECT_EQ(std::string(e.what()),
              "tnd_tp NCCL rank 2: ncclAllGather(logits) failed: code=3");
  }

  now = std::chrono::steady_clock::time_point{};
  try {
    check_nccl_call(kFakeInProgress, kFakeSuccess, kFakeInProgress,
                    "tnd_ep NCCL", "ncclAllGather(counts)", -1,
                    std::chrono::milliseconds(5),
                    [&]() { return kFakeInProgress; }, yield, clock, fake_err);
    FAIL() << "expected std::runtime_error for a timeout";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("still in progress"),
              std::string::npos);
  }
}
