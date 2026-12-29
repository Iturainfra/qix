// Test-only rank-failure fault-injector suite.
// Runs on a 2-rank CPU rig using forked POSIX child processes (each in its own
// process group via setsid()) driving the real ServeLoop compiled with
// TND_TESTING (target: tnd_server_engine_testing). Each child installs
// make_env_fault_hook() (fault_injector.h) as ServeLoop's fault hook.
// Production tnd_server_engine does NOT define TND_TESTING and has no hook.
// The parent forks every rank before it starts any thread (FaultTcpProxy).

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "csrc/server/serve_loop.h"
#include "tests/fault/fault_injector.h"

namespace tnd {
namespace fault {
namespace {

struct EnvGuard {
  std::vector<std::pair<std::string, std::pair<bool, std::string>>> saved;

  void set(const char *k, const char *v) {
    save_once(k);
    ::setenv(k, v, 1);
  }

  void unset(const char *k) {
    save_once(k);
    ::unsetenv(k);
  }

  void save_once(const char *k) {
    for (const auto &e : saved) {
      if (e.first == k)
        return;
    }
    const char *old = std::getenv(k);
    saved.push_back({k, {old != nullptr, old != nullptr ? old : ""}});
  }

  ~EnvGuard() {
    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
      if (it->second.first)
        ::setenv(it->first.c_str(), it->second.second.c_str(), 1);
      else
        ::unsetenv(it->first.c_str());
    }
  }
};

struct FaultHookResetGuard {
  ~FaultHookResetGuard() { server::reset_fault_hook_for_test(); }
};

void clear_fault_env() {
  for (const char *k : {"TND_FAULT_INJECT_TEST", "TND_FAULT_POINT",
                        "TND_FAULT_RANK", "TND_FAULT_STEP",
                        "TND_FAULT_ONCE", "TND_FAULT_MARKER_FILE",
                        "TND_FAULT_ACTION", "TND_FAULT_ACK_FILE",
                        "TND_FAULT_PAUSE_MS", "TND_FAULT_ALLOW_SHARED_PG",
                        "TND_EP_WORLD1"}) {
    ::unsetenv(k);
  }
}

struct ChildSpec {
  int32_t rank = 0;
  int32_t world = 2;
  int32_t port = 0;
  int32_t max_new_tokens = 6;
  int32_t timeout_ms = 5000;
  int32_t step_delay_ms = 0;
  bool spawn_grandchild = false;
  std::string log_path;
  std::string grandchild_pid_path;
  std::vector<std::pair<std::string, std::string>> env;
};

int run_rank_child(const ChildSpec &spec) {
  ::setsid();
  const int log_fd =
      ::open(spec.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (log_fd >= 0) {
    ::dup2(log_fd, STDERR_FILENO);
    ::close(log_fd);
  }
  clear_fault_env();
  ::setenv("TND_EP_WORLD_SIZE", std::to_string(spec.world).c_str(), 1);
  ::setenv("TND_EP_RANK", std::to_string(spec.rank).c_str(), 1);
  ::setenv("TND_EP_CONVOY_PORT", std::to_string(spec.port).c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", std::to_string(spec.timeout_ms).c_str(),
           1);
  for (const auto &kv : spec.env) {
    ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
  }
  server::set_fault_hook_for_test(make_env_fault_hook());

  if (spec.spawn_grandchild && !spec.grandchild_pid_path.empty()) {
    const pid_t gc = ::fork();
    if (gc == 0) {
      // Same process group as rank child (no setsid()).
      ::sleep(60);
      ::_exit(0);
    }
    if (gc > 0) {
      write_text_file_atomic(spec.grandchild_pid_path, std::to_string(gc) + "\n");
    }
  }

  server::ForwardSampleFn stub =
      [&](const BatchAssembler::AssembledBatch &b,
          const server::ServerSamplingParams &,
          const std::vector<std::vector<int32_t>> *,
          const server::RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
          int32_t *, int32_t *, int32_t *) -> int32_t {
    if (spec.step_delay_ms > 0) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(spec.step_delay_ms));
    }
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 7;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'a');
  };

  try {
    server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    server::ServeLoop loop(cfg, stub, decode);
    loop.open_for_test();
    auto sink = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = spec.max_new_tokens;
    sp.temperature = 0.0f;
    if (!loop.submit({1, 2, 3}, sp, sink).accepted) {
      std::fprintf(stderr, "submit refused on rank %d\n", spec.rank);
      std::fflush(stderr);
      return 3;
    }
    for (int i = 0; i < 400; ++i) {
      loop.run_iteration_for_test();
      if (loop.fatal()) {
        std::fflush(stderr);
        return 2;
      }
      if (loop.idle_for_test()) {
        std::fflush(stderr);
        return 0;
      }
    }
    std::fprintf(stderr, "rank %d hit iteration limit\n", spec.rank);
    std::fflush(stderr);
    return 4;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FATAL uncaught on rank %d: %s\n", spec.rank, e.what());
    std::fflush(stderr);
    return 2;
  }
}

RankChild spawn_rank(const ChildSpec &spec) {
  ::fflush(nullptr);
  const pid_t pid = ::fork();
  if (pid < 0)
    throw std::runtime_error("fork failed");
  if (pid == 0) {
    ::_exit(run_rank_child(spec));
  }
  RankChild c;
  c.pid = pid;
  c.pgid = pid;  // child calls setsid() immediately
  c.log_path = spec.log_path;
  c.grandchild_pid_path = spec.grandchild_pid_path;
  return c;
}

TEST(FaultInjectorCpp, DisabledByDefaultZeroFires) {
  TempDir tmp;
  const int32_t port = free_loopback_port();
  ASSERT_GT(port, 0);
  const std::string marker = tmp.path("markers.jsonl");

  ChildSpec s0;
  s0.rank = 0;
  s0.port = port;
  s0.log_path = tmp.path("rank0.log");
  // Deliberately omit TND_FAULT_INJECT_TEST while setting TND_FAULT_POINT.
  s0.env = {{"TND_FAULT_POINT", "between_steps"},
            {"TND_FAULT_ACTION", "sigkill_pg"},
            {"TND_FAULT_MARKER_FILE", marker}};
  ChildSpec s1 = s0;
  s1.rank = 1;
  s1.log_path = tmp.path("rank1.log");

  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);
  int st0 = 0, st1 = 0;
  ASSERT_TRUE(r0.wait_exit(10000, &st0)) << read_text_file(r0.log_path);
  ASSERT_TRUE(r1.wait_exit(10000, &st1)) << read_text_file(r1.log_path);
  EXPECT_TRUE(WIFEXITED(st0) && WEXITSTATUS(st0) == 0) << read_text_file(r0.log_path);
  EXPECT_TRUE(WIFEXITED(st1) && WEXITSTATUS(st1) == 0) << read_text_file(r1.log_path);
  EXPECT_TRUE(read_text_file(marker).empty());
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
}

void run_sigkill_rank1_test(const char *point, int64_t step) {
  TempDir tmp;
  const int32_t port = free_loopback_port();
  ASSERT_GT(port, 0);
  const std::string marker = tmp.path("markers.jsonl");
  const std::string gc_file = tmp.path("rank1_gc.pid");

  ChildSpec s0;
  s0.rank = 0;
  s0.port = port;
  s0.max_new_tokens = 20;
  s0.log_path = tmp.path("rank0.log");

  ChildSpec s1;
  s1.rank = 1;
  s1.port = port;
  s1.max_new_tokens = 20;
  s1.spawn_grandchild = true;
  s1.log_path = tmp.path("rank1.log");
  s1.grandchild_pid_path = gc_file;
  s1.env = {{"TND_FAULT_INJECT_TEST", "1"},
            {"TND_FAULT_POINT", point},
            {"TND_FAULT_RANK", "1"},
            {"TND_FAULT_STEP", std::to_string(step)},
            {"TND_FAULT_ACTION", "ready_and_wait"},
            {"TND_FAULT_PAUSE_MS", "15000"},
            {"TND_FAULT_MARKER_FILE", marker}};

  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);

  FaultMarker m;
  ASSERT_TRUE(wait_for_fault_marker(marker, point, 1, 10000, &m))
      << "rank0:\n" << read_text_file(r0.log_path)
      << "\nrank1:\n" << read_text_file(r1.log_path);
  EXPECT_EQ(m.pid, r1.pid);
  EXPECT_EQ(m.pgid, r1.pgid);
  EXPECT_GE(m.step, step);

  const pid_t gc_pid = r1.read_grandchild_pid();
  ASSERT_GT(gc_pid, 1);
  ASSERT_TRUE(is_pid_alive(gc_pid));

  r1.kill_group(SIGKILL);
  EXPECT_TRUE(wait_pid_dead(r1.pid, 3000));
  EXPECT_TRUE(wait_pid_dead(gc_pid, 3000));
  r1.reap();

  int st0 = 0;
  ASSERT_TRUE(r0.wait_exit(10000, &st0)) << read_text_file(r0.log_path);
  EXPECT_TRUE(WIFEXITED(st0) && WEXITSTATUS(st0) == 2) << read_text_file(r0.log_path);
  const std::string log0 = read_text_file(r0.log_path);
  EXPECT_NE(log0.find("rank 1"), std::string::npos) << log0;
  EXPECT_TRUE(log0.find("closed") != std::string::npos ||
              log0.find("exited") != std::string::npos)
      << log0;
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(gc_pid, 2000));
}

TEST(FaultInjectorCpp, SigkillBetweenStepsRank1) {
  run_sigkill_rank1_test("between_steps", 1);
}

TEST(FaultInjectorCpp, SigkillBeforeExchangeRank1) {
  run_sigkill_rank1_test("before_exchange", 1);
}

TEST(FaultInjectorCpp, SigkillInPrefillRank1) {
  run_sigkill_rank1_test("in_prefill", 0);
}

TEST(FaultInjectorCpp, SigkillRank0) {
  TempDir tmp;
  const int32_t port = free_loopback_port();
  ASSERT_GT(port, 0);
  const std::string marker = tmp.path("markers.jsonl");
  const std::string gc_file = tmp.path("rank0_gc.pid");

  ChildSpec s0;
  s0.rank = 0;
  s0.port = port;
  s0.max_new_tokens = 20;
  s0.spawn_grandchild = true;
  s0.log_path = tmp.path("rank0.log");
  s0.grandchild_pid_path = gc_file;
  s0.env = {{"TND_FAULT_INJECT_TEST", "1"},
            {"TND_FAULT_POINT", "before_exchange"},
            {"TND_FAULT_RANK", "0"},
            {"TND_FAULT_STEP", "1"},
            {"TND_FAULT_ACTION", "ready_and_wait"},
            {"TND_FAULT_PAUSE_MS", "15000"},
            {"TND_FAULT_MARKER_FILE", marker}};

  ChildSpec s1;
  s1.rank = 1;
  s1.port = port;
  s1.max_new_tokens = 20;
  s1.log_path = tmp.path("rank1.log");

  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);

  FaultMarker m;
  ASSERT_TRUE(wait_for_fault_marker(marker, "before_exchange", 0, 10000, &m))
      << "rank0:\n" << read_text_file(r0.log_path)
      << "\nrank1:\n" << read_text_file(r1.log_path);
  const pid_t gc_pid = r0.read_grandchild_pid();
  ASSERT_GT(gc_pid, 1);
  ASSERT_TRUE(is_pid_alive(gc_pid));

  r0.kill_group(SIGKILL);
  EXPECT_TRUE(wait_pid_dead(r0.pid, 3000));
  EXPECT_TRUE(wait_pid_dead(gc_pid, 3000));
  r0.reap();

  int st1 = 0;
  ASSERT_TRUE(r1.wait_exit(10000, &st1)) << read_text_file(r1.log_path);
  EXPECT_TRUE(WIFEXITED(st1) && WEXITSTATUS(st1) == 2) << read_text_file(r1.log_path);
  const std::string log1 = read_text_file(r1.log_path);
  EXPECT_TRUE(log1.find("heartbeat link") != std::string::npos ||
              log1.find("coordinator") != std::string::npos ||
              log1.find("rendezvous") != std::string::npos)
      << log1;
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(gc_pid, 2000));
}

TEST(FaultInjectorCpp, SigstopRank1DetectedByCoordinator) {
  TempDir tmp;
  const int32_t port = free_loopback_port();
  ASSERT_GT(port, 0);
  const std::string marker = tmp.path("markers.jsonl");

  ChildSpec s0;
  s0.rank = 0;
  s0.port = port;
  s0.max_new_tokens = 20;
  s0.log_path = tmp.path("rank0.log");

  ChildSpec s1;
  s1.rank = 1;
  s1.port = port;
  s1.max_new_tokens = 20;
  s1.log_path = tmp.path("rank1.log");
  s1.env = {{"TND_FAULT_INJECT_TEST", "1"},
            {"TND_FAULT_POINT", "before_exchange"},
            {"TND_FAULT_RANK", "1"},
            {"TND_FAULT_STEP", "1"},
            {"TND_FAULT_ACTION", "sigstop"},
            {"TND_FAULT_MARKER_FILE", marker}};

  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);

  FaultMarker m;
  ASSERT_TRUE(wait_for_fault_marker(marker, "before_exchange", 1, 10000, &m))
      << "rank0:\n" << read_text_file(r0.log_path)
      << "\nrank1:\n" << read_text_file(r1.log_path);
  ASSERT_TRUE(r1.wait_stopped(5000)) << read_text_file(r1.log_path);

  int st0 = 0;
  ASSERT_TRUE(r0.wait_exit(10000, &st0)) << read_text_file(r0.log_path);
  EXPECT_TRUE(WIFEXITED(st0) && WEXITSTATUS(st0) == 2) << read_text_file(r0.log_path);
  const std::string log0 = read_text_file(r0.log_path);
  EXPECT_NE(log0.find("rank 1"), std::string::npos) << log0;
  EXPECT_TRUE(log0.find("no heartbeat") != std::string::npos ||
              log0.find("silent") != std::string::npos)
      << log0;

  r1.reap();
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
}

TEST(FaultInjectorCpp, CommWrapperDropPeerStallsAndAborts) {
  TempDir tmp;
  const int32_t upstream_port = free_loopback_port();
  ASSERT_GT(upstream_port, 0);
  FaultTcpProxy proxy(upstream_port);

  ChildSpec s0;
  s0.rank = 0;
  s0.port = upstream_port;
  s0.max_new_tokens = 20;
  s0.step_delay_ms = 20;
  s0.log_path = tmp.path("rank0.log");

  ChildSpec s1;
  s1.rank = 1;
  s1.port = proxy.listen_port();
  s1.max_new_tokens = 20;
  s1.step_delay_ms = 20;
  s1.log_path = tmp.path("rank1.log");

  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);
  proxy.start();  // after both forks

  ASSERT_TRUE(proxy.wait_for_convoy_responses(1, 10000))
      << "rank0:\n" << read_text_file(r0.log_path)
      << "\nrank1:\n" << read_text_file(r1.log_path);
  proxy.set_drop_client_to_server(true);

  int st0 = 0;
  ASSERT_TRUE(r0.wait_exit(10000, &st0)) << read_text_file(r0.log_path);
  EXPECT_TRUE(WIFEXITED(st0) && WEXITSTATUS(st0) == 2) << read_text_file(r0.log_path);
  const std::string log0 = read_text_file(r0.log_path);
  EXPECT_NE(log0.find("rank 1"), std::string::npos) << log0;
  EXPECT_TRUE(log0.find("no heartbeat") != std::string::npos ||
              log0.find("silent") != std::string::npos)
      << log0;

  r1.reap();
  proxy.stop();
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
}

TEST(FaultInjectorCpp, CommWrapperDelayPeerAddsLatency) {
  TempDir tmp;
  const int32_t upstream_port = free_loopback_port();
  ASSERT_GT(upstream_port, 0);
  FaultTcpProxy proxy(upstream_port);
  proxy.set_report_delay_ms(150);

  ChildSpec s0;
  s0.rank = 0;
  s0.port = upstream_port;
  s0.max_new_tokens = 4;
  s0.log_path = tmp.path("rank0.log");

  ChildSpec s1;
  s1.rank = 1;
  s1.port = proxy.listen_port();
  s1.max_new_tokens = 4;
  s1.log_path = tmp.path("rank1.log");

  const auto t0 = std::chrono::steady_clock::now();
  RankChild r0 = spawn_rank(s0);
  RankChild r1 = spawn_rank(s1);
  proxy.start();  // after both forks

  int st0 = 0, st1 = 0;
  ASSERT_TRUE(r0.wait_exit(15000, &st0)) << read_text_file(r0.log_path);
  ASSERT_TRUE(r1.wait_exit(15000, &st1)) << read_text_file(r1.log_path);
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0)
          .count();
  proxy.stop();

  EXPECT_TRUE(WIFEXITED(st0) && WEXITSTATUS(st0) == 0) << read_text_file(r0.log_path);
  EXPECT_TRUE(WIFEXITED(st1) && WEXITSTATUS(st1) == 0) << read_text_file(r1.log_path);
  EXPECT_GE(elapsed_ms, 350);
  EXPECT_GE(proxy.delayed_events(), 3);
  EXPECT_TRUE(wait_pid_dead(r0.pid, 2000));
  EXPECT_TRUE(wait_pid_dead(r1.pid, 2000));
}

TEST(FaultInjectorCpp, InProcessCallbackHookAndReset) {
  EnvGuard env;
  FaultHookResetGuard reset_guard;
  const int32_t port = free_loopback_port();
  ASSERT_GT(port, 0);
  env.set("TND_EP_WORLD_SIZE", "1");
  env.set("TND_EP_WORLD1", "1");
  env.set("TND_EP_RANK", "0");
  env.set("TND_EP_CONVOY_PORT", std::to_string(port).c_str());

  std::vector<std::string> seen;
  server::set_fault_hook_for_test(
      [&](const char *point, int32_t rank, int64_t) {
        EXPECT_EQ(rank, 0);
        seen.emplace_back(point);
      });

  server::ForwardSampleFn stub =
      [](const BatchAssembler::AssembledBatch &b,
         const server::ServerSamplingParams &,
         const std::vector<std::vector<int32_t>> *,
         const server::RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
         int32_t *, int32_t *, int32_t *) -> int32_t {
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };

  server::ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  server::ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  auto s1 = std::make_shared<server::CollectingSink>();
  server::ServerSamplingParams sp;
  sp.max_new_tokens = 3;
  sp.temperature = 0.0f;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, s1).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  EXPECT_TRUE(s1->done);

  auto saw = [&](const char *pt) {
    for (const auto &s : seen) {
      if (s == pt)
        return true;
    }
    return false;
  };
  EXPECT_TRUE(saw("between_steps"));
  EXPECT_TRUE(saw("before_exchange"));
  EXPECT_TRUE(saw("in_prefill"));

  const size_t before_reset = seen.size();
  server::reset_fault_hook_for_test();
  auto s2 = std::make_shared<server::CollectingSink>();
  ASSERT_TRUE(loop.submit({4, 5, 6}, sp, s2).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  EXPECT_TRUE(s2->done);
  EXPECT_EQ(seen.size(), before_reset);
}

TEST(FaultInjectorCpp, InPrefillSkipsDecodeOnlyStep) {
  EnvGuard env;
  FaultHookResetGuard reset_guard;
  env.unset("TND_EP_WORLD_SIZE");
  env.unset("TND_EP_WORLD1");
  env.unset("TND_EP_RANK");
  env.unset("TND_EP_CONVOY_PORT");

  std::vector<int64_t> prefill_steps;
  server::set_fault_hook_for_test(
      [&](const char *point, int32_t, int64_t step) {
        if (std::strcmp(point, "in_prefill") == 0)
          prefill_steps.push_back(step);
      });

  server::ForwardSampleFn stub =
      [](const BatchAssembler::AssembledBatch &b,
         const server::ServerSamplingParams &,
         const std::vector<std::vector<int32_t>> *,
         const server::RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
         int32_t *, int32_t *, int32_t *) -> int32_t {
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };

  server::ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  server::ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  auto sink = std::make_shared<server::CollectingSink>();
  server::ServerSamplingParams sp;
  sp.max_new_tokens = 4;
  sp.temperature = 0.0f;
  ASSERT_TRUE(loop.submit({1, 2, 3, 4}, sp, sink).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  EXPECT_TRUE(sink->done);
  EXPECT_EQ(prefill_steps.size(), 1u);
}

TEST(FaultInjectorCpp, InProcessCommWrapperDropDelayAndStuck) {
  FaultCommWrapper w;
  int calls = 0;

  w.set_drop_peer(1);
  EXPECT_FALSE(w.invoke(1, [&] { ++calls; }));
  EXPECT_EQ(calls, 0);
  EXPECT_TRUE(w.invoke(0, [&] { ++calls; }));
  EXPECT_EQ(calls, 1);

  w.set_drop_peer(-1);
  w.set_delay_ms(40);
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_TRUE(w.invoke(1, [&] { ++calls; }));
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  EXPECT_GE(ms, 30);
  EXPECT_EQ(calls, 2);

  w.set_delay_ms(0);
  w.set_stuck(true, 100);
  EXPECT_FALSE(w.invoke(1, [&] { ++calls; }));
  EXPECT_EQ(calls, 2);

  w.set_stuck(true, 5000);
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    w.release();
  });
  EXPECT_TRUE(w.invoke(1, [&] { ++calls; }));
  releaser.join();
  EXPECT_EQ(calls, 3);
}

}  // namespace
}  // namespace fault
}  // namespace tnd
