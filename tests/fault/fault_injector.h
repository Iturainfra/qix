#pragma once

// Test-only rank-failure fault-injection harness.
// Host-only POSIX C++17: no torch, no CUDA, no NCCL.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace tnd {
namespace fault {

constexpr uint32_t kConvoyMagic = 0x544E4331u;  // "TNC1"
constexpr uint32_t kBeatMagic = 0x544E4842u;    // "TNHB"
constexpr size_t kConvoyResponseBytes = 56;

inline void set_no_sigpipe(int fd) {
#if defined(SO_NOSIGPIPE)
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

inline void set_nonblocking(int fd) {
  const int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl >= 0) {
    ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
  }
}

inline ssize_t send_nosig(int fd, const void *buf, size_t len) {
#ifdef MSG_NOSIGNAL
  return ::send(fd, buf, len, MSG_NOSIGNAL);
#else
  return ::send(fd, buf, len, 0);
#endif
}

inline int32_t free_loopback_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) < 0) {
    ::close(fd);
    return -1;
  }
  const int32_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

inline std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in)
    return "";
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline bool write_text_file_atomic(const std::string &path,
                                   const std::string &content) {
  const std::string tmp = path + ".tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0)
    return false;
  size_t put = 0;
  while (put < content.size()) {
    const ssize_t w = ::write(fd, content.data() + put, content.size() - put);
    if (w < 0) {
      if (errno == EINTR)
        continue;
      ::close(fd);
      ::unlink(tmp.c_str());
      return false;
    }
    put += static_cast<size_t>(w);
  }
  ::close(fd);
  return ::rename(tmp.c_str(), path.c_str()) == 0;
}

class TempDir {
public:
  TempDir() {
    char tmpl[] = "/tmp/tnd_fault_XXXXXX";
    char *res = ::mkdtemp(tmpl);
    if (res == nullptr) {
      throw std::runtime_error(std::string("mkdtemp failed: ") +
                               std::strerror(errno));
    }
    dir_ = res;
  }

  ~TempDir() {
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string &f : files_) {
      ::unlink(f.c_str());
      ::unlink((f + ".tmp").c_str());
    }
    if (!dir_.empty())
      ::rmdir(dir_.c_str());
  }

  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;

  const std::string &dir() const { return dir_; }

  std::string path(const std::string &name) {
    const std::string full = dir_ + "/" + name;
    std::lock_guard<std::mutex> lk(mu_);
    files_.push_back(full);
    return full;
  }

private:
  std::string dir_;
  std::mutex mu_;
  std::vector<std::string> files_;
};

struct FaultMarker {
  std::string point;
  int32_t rank = -1;
  int64_t step = 0;
  pid_t pid = -1;
  pid_t pgid = -1;
};

inline bool extract_json_string(const std::string &line, const char *key,
                                std::string *out) {
  const std::string needle = std::string("\"") + key + "\":\"";
  const size_t pos = line.find(needle);
  if (pos == std::string::npos)
    return false;
  const size_t start = pos + needle.size();
  const size_t end = line.find('"', start);
  if (end == std::string::npos)
    return false;
  *out = line.substr(start, end - start);
  return true;
}

inline bool extract_json_i64(const std::string &line, const char *key,
                             int64_t *out) {
  const std::string needle = std::string("\"") + key + "\":";
  const size_t pos = line.find(needle);
  if (pos == std::string::npos)
    return false;
  const char *p = line.c_str() + pos + needle.size();
  while (*p == ' ' || *p == '\t')
    ++p;
  if (std::strncmp(p, "null", 4) == 0) {
    *out = -1;
    return true;
  }
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(p, &end, 10);
  if (end == p || errno != 0)
    return false;
  *out = static_cast<int64_t>(v);
  return true;
}

inline bool parse_fault_marker_line(const std::string &line, FaultMarker *out) {
  if (line.find("\"event\":\"fault_point\"") == std::string::npos)
    return false;
  FaultMarker m;
  int64_t rank = -1;
  int64_t step = 0;
  int64_t pid = -1;
  int64_t pgid = -1;
  if (!extract_json_string(line, "point", &m.point))
    return false;
  if (!extract_json_i64(line, "rank", &rank))
    return false;
  if (!extract_json_i64(line, "step", &step))
    return false;
  if (!extract_json_i64(line, "pid", &pid))
    return false;
  if (!extract_json_i64(line, "pgid", &pgid))
    return false;
  m.rank = static_cast<int32_t>(rank);
  m.step = step;
  m.pid = static_cast<pid_t>(pid);
  m.pgid = static_cast<pid_t>(pgid);
  *out = m;
  return true;
}

inline bool wait_for_fault_marker(const std::string &path,
                                  const std::string &point, int32_t rank,
                                  int timeout_ms, FaultMarker *out) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    const std::string text = read_text_file(path);
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
      FaultMarker m;
      if (parse_fault_marker_line(line, &m) && m.point == point &&
          (rank < 0 || m.rank == rank)) {
        if (out != nullptr)
          *out = m;
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

// The state letter of `pid` ('R', 'S', 'T', 'Z', ...), or '\0' when it is
// gone. Linux reads /proc/<pid>/stat. macOS has no /proc, so it asks ps(1),
// whose STAT column starts with the same letters.
inline char proc_stat_state(pid_t pid) {
  if (pid <= 0)
    return '\0';
#ifdef __linux__
  const std::string stat_path = "/proc/" + std::to_string(pid) + "/stat";
  const std::string stat = read_text_file(stat_path);
  const size_t rp = stat.rfind(')');
  if (rp == std::string::npos)
    return '\0';
  size_t i = rp + 1;
  while (i < stat.size() && (stat[i] == ' ' || stat[i] == '\t'))
    ++i;
  return (i < stat.size()) ? stat[i] : '\0';
#else
  const std::string cmd =
      "ps -o stat= -p " + std::to_string(pid) + " 2>/dev/null";
  FILE *ps = ::popen(cmd.c_str(), "r");
  if (ps == nullptr)
    return '\0';
  char buf[32] = {0};
  const bool got = std::fgets(buf, sizeof(buf), ps) != nullptr;
  ::pclose(ps);
  if (!got)
    return '\0';
  for (const char c : buf) {
    if (c == '\0' || c == '\n')
      break;
    if (c != ' ' && c != '\t')
      return c;
  }
  return '\0';
#endif
}

inline bool is_pid_alive(pid_t pid) {
  if (pid <= 0)
    return false;
  const char st = proc_stat_state(pid);
  if (st != '\0') {
    return st != 'Z' && st != 'X';
  }
  if (::kill(pid, 0) == 0)
    return true;
  return errno == EPERM;
}

inline bool is_process_stopped(pid_t pid) {
  const char st = proc_stat_state(pid);
  return st == 'T' || st == 't';
}

inline bool wait_pid_dead(pid_t pid, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!is_pid_alive(pid))
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return !is_pid_alive(pid);
}

struct RankChild {
  pid_t pid = -1;
  pid_t pgid = -1;
  std::string log_path;
  std::string grandchild_pid_path;
  bool reaped = false;
  int last_status = 0;

  RankChild() = default;
  RankChild(const RankChild &) = delete;
  RankChild &operator=(const RankChild &) = delete;

  RankChild(RankChild &&other) noexcept
      : pid(other.pid), pgid(other.pgid), log_path(std::move(other.log_path)),
        grandchild_pid_path(std::move(other.grandchild_pid_path)),
        reaped(other.reaped), last_status(other.last_status) {
    other.pid = -1;
    other.pgid = -1;
    other.reaped = true;
  }

  RankChild &operator=(RankChild &&other) noexcept {
    if (this != &other) {
      reap();
      pid = other.pid;
      pgid = other.pgid;
      log_path = std::move(other.log_path);
      grandchild_pid_path = std::move(other.grandchild_pid_path);
      reaped = other.reaped;
      last_status = other.last_status;
      other.pid = -1;
      other.pgid = -1;
      other.reaped = true;
    }
    return *this;
  }

  ~RankChild() { reap(); }

  void kill_group(int sig) const {
    if (pgid <= 1 || pgid == ::getpgrp()) {
      throw std::runtime_error(
          "refusing to signal caller or invalid process group: " +
          std::to_string(pgid));
    }
    ::kill(-pgid, sig);
  }

  pid_t read_grandchild_pid() const {
    if (grandchild_pid_path.empty())
      return -1;
    const std::string raw = read_text_file(grandchild_pid_path);
    if (raw.empty())
      return -1;
    char *end = nullptr;
    const long long v = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || v <= 0)
      return -1;
    return static_cast<pid_t>(v);
  }

  bool wait_stopped(int timeout_ms) const {
    if (pid <= 0 || reaped)
      return false;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      int st = 0;
      const pid_t r = ::waitpid(pid, &st, WNOHANG | WUNTRACED);
      if (r == pid && WIFSTOPPED(st))
        return true;
      if (is_process_stopped(pid))
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return is_process_stopped(pid);
  }

  bool wait_exit(int timeout_ms, int *status_out = nullptr) {
    if (pid <= 0)
      return true;
    if (reaped) {
      if (status_out != nullptr)
        *status_out = last_status;
      return true;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      int st = 0;
      const pid_t r = ::waitpid(pid, &st, WNOHANG);
      if (r == pid) {
        reaped = true;
        last_status = st;
        if (status_out != nullptr)
          *status_out = st;
        return true;
      }
      if (r < 0 && errno == ECHILD) {
        reaped = true;
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
  }

  void reap() {
    const pid_t gc = read_grandchild_pid();
    if (pid > 0 && !reaped) {
      if (pgid > 1 && pgid != ::getpgrp()) {
        ::kill(-pgid, SIGCONT);
        ::kill(-pgid, SIGKILL);
      } else {
        ::kill(pid, SIGCONT);
        ::kill(pid, SIGKILL);
      }
      int st = 0;
      for (;;) {
        const pid_t r = ::waitpid(pid, &st, 0);
        if (r == pid || (r < 0 && errno == ECHILD))
          break;
        if (r < 0 && errno != EINTR)
          break;
      }
      last_status = st;
      reaped = true;
    }
    if (gc > 1 && gc != ::getpid() && is_pid_alive(gc)) {
      ::kill(gc, SIGKILL);
    }
  }
};

// The fault action a forked rank child installs with
// server::set_fault_hook_for_test. It reads TND_FAULT_* once, when called (the
// child calls it after setting its environment); tests/fault/injector.py
// fault_env writes the same names for the Python rig. Returns an empty function
// unless TND_FAULT_INJECT_TEST=1. Test-only: no production module reads these.
using FaultHook = std::function<void(const char *point, int32_t rank, int64_t step)>;

inline bool parse_fault_i64(const char *raw, int64_t *out) {
  if (raw == nullptr || raw[0] == '\0')
    return false;
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(raw, &end, 10);
  if (end == raw || *end != '\0' || errno != 0)
    return false;
  *out = static_cast<int64_t>(v);
  return true;
}

inline void append_fault_marker(const std::string &path, const std::string &line) {
  if (path.empty())
    return;
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
  if (fd < 0)
    return;
  size_t put = 0;
  while (put < line.size()) {
    const ssize_t w = ::write(fd, line.data() + put, line.size() - put);
    if (w < 0) {
      if (errno == EINTR)
        continue;
      break;
    }
    put += static_cast<size_t>(w);
  }
  ::close(fd);
}

inline FaultHook make_env_fault_hook() {
  const auto env = [](const char *k) {
    const char *v = std::getenv(k);
    return std::string(v != nullptr ? v : "");
  };
  if (env("TND_FAULT_INJECT_TEST") != "1")
    return {};
  struct Config {
    std::string point, marker_file, action, ack_file;
    int64_t rank = -1;  // -1: any rank
    int64_t step = 0;
    int64_t pause_ms = 10000;
    bool once = true;
    bool allow_shared_pg = false;
  };
  auto cfg = std::make_shared<Config>();
  cfg->point = env("TND_FAULT_POINT");
  cfg->marker_file = env("TND_FAULT_MARKER_FILE");
  cfg->action = env("TND_FAULT_ACTION");
  if (cfg->action.empty())
    cfg->action = "ready_and_wait";
  cfg->ack_file = env("TND_FAULT_ACK_FILE");
  cfg->once = env("TND_FAULT_ONCE") != "0";
  cfg->allow_shared_pg = env("TND_FAULT_ALLOW_SHARED_PG") == "1";
  // A set but malformed number disarms the hook, as a wrong point name does.
  if (!env("TND_FAULT_RANK").empty() &&
      !parse_fault_i64(std::getenv("TND_FAULT_RANK"), &cfg->rank))
    return {};
  if (!env("TND_FAULT_STEP").empty() &&
      !parse_fault_i64(std::getenv("TND_FAULT_STEP"), &cfg->step))
    return {};
  int64_t pause = 0;
  if (parse_fault_i64(std::getenv("TND_FAULT_PAUSE_MS"), &pause))
    cfg->pause_ms = std::clamp<int64_t>(pause, 0, 30000);
  auto fired = std::make_shared<std::atomic<bool>>(false);

  return [cfg, fired](const char *point, int32_t rank, int64_t step) {
    if (cfg->point != point)
      return;
    if (cfg->rank >= 0 && cfg->rank != static_cast<int64_t>(rank))
      return;
    if (step < cfg->step)
      return;
    if (cfg->once && fired->exchange(true))
      return;
    const pid_t pid = ::getpid();
    const pid_t pgid = ::getpgrp();
    const std::string line =
        std::string("{\"event\":\"fault_point\",\"point\":\"") + point +
        "\",\"rank\":" + std::to_string(rank) +
        ",\"step\":" + std::to_string(step) +
        ",\"pid\":" + std::to_string(pid) +
        ",\"pgid\":" + std::to_string(pgid) + "}\n";
    append_fault_marker(cfg->marker_file, line);
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
    const std::string &action = cfg->action;
    if (action == "sigkill_pg") {
      if (pgid != pid && !cfg->allow_shared_pg) {
        throw std::runtime_error("fault hook refused sigkill_pg: process group " +
                                 std::to_string(pgid) + " != pid " +
                                 std::to_string(pid));
      }
      ::kill(-pgid, SIGKILL);
      ::_exit(137);
    }
    if (action == "sigstop") {
      ::kill(pid, SIGSTOP);
      return;
    }
    if (action == "throw") {
      throw std::runtime_error(std::string("fault hook point=") + point +
                               " rank=" + std::to_string(rank) +
                               " step=" + std::to_string(step));
    }
    if (action.rfind("delay_ms:", 0) == 0) {
      int64_t ms = 0;
      if (parse_fault_i64(action.c_str() + 9, &ms)) {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(std::clamp<int64_t>(ms, 0, 30000)));
      }
      return;
    }
    // ready_and_wait: stay at the point until the test signals this process
    // group or creates the ack file, at most pause_ms.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg->pause_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      if (!cfg->ack_file.empty() && ::access(cfg->ack_file.c_str(), F_OK) == 0)
        return;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  };
}

// Single-threaded nonblocking poll() TCP proxy sitting between rank 1 and
// rank 0's ConvoyCoordinator listener. The constructor binds and listens; the
// relay thread starts only in start(), after the test has forked its ranks.
// - Drop mode discards all client->server bytes (both "TNC1" reports and "TNHB"
//   heartbeats) while keeping sockets open so the coordinator triggers kSilent.
// - Delay mode delays ONLY "TNC1" convoy report bytes; "TNHB" heartbeats relay
//   immediately so normal liveness never false-fires.
class FaultTcpProxy {
public:
  explicit FaultTcpProxy(int32_t upstream_port) : upstream_port_(upstream_port) {
    lfd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd_ < 0)
      throw std::runtime_error("FaultTcpProxy socket failed");
    int one = 1;
    ::setsockopt(lfd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lfd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
      ::close(lfd_);
      throw std::runtime_error("FaultTcpProxy bind failed");
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(lfd_, reinterpret_cast<sockaddr *>(&addr), &len) < 0) {
      ::close(lfd_);
      throw std::runtime_error("FaultTcpProxy getsockname failed");
    }
    listen_port_ = ntohs(addr.sin_port);
    if (::listen(lfd_, 64) < 0) {
      ::close(lfd_);
      throw std::runtime_error("FaultTcpProxy listen failed");
    }
    set_nonblocking(lfd_);
  }

  // Starts the relay thread. Call it after every fork(): a child forked while
  // this thread runs can inherit a lock the thread held (malloc, stdio) and
  // deadlock. Peers can connect before start(); the kernel queues them on the
  // listening socket until the thread accepts.
  void start() {
    if (!worker_.joinable() && !stopped_.load(std::memory_order_acquire))
      worker_ = std::thread(&FaultTcpProxy::run_, this);
  }

  ~FaultTcpProxy() { stop(); }

  FaultTcpProxy(const FaultTcpProxy &) = delete;
  FaultTcpProxy &operator=(const FaultTcpProxy &) = delete;

  int32_t listen_port() const { return listen_port_; }

  void set_drop_client_to_server(bool drop) {
    drop_c2s_.store(drop, std::memory_order_release);
  }

  void set_report_delay_ms(int ms) {
    report_delay_ms_.store(std::max(0, ms), std::memory_order_release);
  }

  int64_t convoy_responses() const {
    return convoy_responses_.load(std::memory_order_acquire);
  }

  int64_t delayed_events() const {
    return delayed_events_.load(std::memory_order_acquire);
  }

  bool wait_for_convoy_responses(int64_t target, int timeout_ms) const {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      if (convoy_responses() >= target)
        return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return convoy_responses() >= target;
  }

  void stop() {
    bool expected = false;
    if (!stopped_.compare_exchange_strong(expected, true))
      return;
    stop_flag_.store(true, std::memory_order_release);
    if (worker_.joinable())
      worker_.join();
    if (lfd_ >= 0) {
      ::close(lfd_);
      lfd_ = -1;
    }
  }

private:
  struct DelayedChunk {
    std::chrono::steady_clock::time_point due;
    std::string data;
  };

  struct Conn {
    int cfd = -1;
    int ufd = -1;
    bool classified = false;
    bool is_convoy = false;
    bool delay_counted = false;
    std::string c2s_raw;
    std::string c2s_out;
    std::string s2c_out;
    size_t s2c_convoy_bytes = 0;
    int64_t convoy_resps_counted = 0;
    std::vector<DelayedChunk> delayed_c2s;
    bool c_eof = false;
    bool u_eof = false;
    bool c_shut_wr = false;
    bool u_shut_wr = false;
    bool closed = false;
  };

  int connect_upstream_() const {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
    while (!stop_flag_.load(std::memory_order_acquire)) {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0)
        return -1;
      set_no_sigpipe(fd);
      sockaddr_in sin{};
      sin.sin_family = AF_INET;
      sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      sin.sin_port = htons(static_cast<uint16_t>(upstream_port_));
      if (::connect(fd, reinterpret_cast<sockaddr *>(&sin), sizeof(sin)) == 0) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        set_nonblocking(fd);
        return fd;
      }
      const int err = errno;
      ::close(fd);
      if ((err != ECONNREFUSED && err != EAGAIN && err != EINTR) ||
          std::chrono::steady_clock::now() >= deadline) {
        return -1;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return -1;
  }

  void queue_c2s_(Conn &c, const char *buf, size_t n,
                  std::chrono::steady_clock::time_point now) {
    if (n == 0 || drop_c2s_.load(std::memory_order_acquire))
      return;
    if (!c.classified) {
      c.c2s_raw.append(buf, n);
      if (c.c2s_raw.size() < 4)
        return;
      uint32_t magic = 0;
      std::memcpy(&magic, c.c2s_raw.data(), sizeof(magic));
      c.is_convoy = (magic == kConvoyMagic);
      c.classified = true;
      std::string prefix;
      prefix.swap(c.c2s_raw);
      const int delay = report_delay_ms_.load(std::memory_order_acquire);
      if (c.is_convoy && delay > 0) {
        c.delayed_c2s.push_back(
            {now + std::chrono::milliseconds(delay), std::move(prefix)});
        if (!c.delay_counted) {
          c.delay_counted = true;
          delayed_events_.fetch_add(1, std::memory_order_release);
        }
      } else {
        c.c2s_out.append(prefix);
      }
      return;
    }
    const int delay = report_delay_ms_.load(std::memory_order_acquire);
    if (c.is_convoy && delay > 0) {
      c.delayed_c2s.push_back(
          {now + std::chrono::milliseconds(delay), std::string(buf, n)});
      if (!c.delay_counted) {
        c.delay_counted = true;
        delayed_events_.fetch_add(1, std::memory_order_release);
      }
    } else {
      c.c2s_out.append(buf, n);
    }
  }

  void run_() {
    std::vector<Conn> conns;
    char buf[4096];
    while (!stop_flag_.load(std::memory_order_acquire)) {
      const auto now = std::chrono::steady_clock::now();
      int poll_ms = 5;
      for (auto &c : conns) {
        if (drop_c2s_.load(std::memory_order_acquire)) {
          c.delayed_c2s.clear();
          c.c2s_raw.clear();
          c.c2s_out.clear();
          continue;
        }
        size_t keep = 0;
        for (size_t i = 0; i < c.delayed_c2s.size(); ++i) {
          if (c.delayed_c2s[i].due <= now) {
            c.c2s_out.append(c.delayed_c2s[i].data);
          } else {
            const int rem = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    c.delayed_c2s[i].due - now)
                    .count());
            poll_ms = std::min(poll_ms, std::max(1, rem));
            if (keep != i)
              c.delayed_c2s[keep] = std::move(c.delayed_c2s[i]);
            ++keep;
          }
        }
        c.delayed_c2s.resize(keep);
      }

      std::vector<pollfd> pfds;
      pfds.reserve(1 + conns.size() * 2);
      pfds.push_back({lfd_, POLLIN, 0});
      std::vector<std::pair<size_t, bool>> slots;  // (conn idx, is_client)
      slots.reserve(conns.size() * 2);
      for (size_t i = 0; i < conns.size(); ++i) {
        const Conn &c = conns[i];
        short ce = 0;
        if (!c.c_eof)
          ce |= POLLIN;
        if (!c.s2c_out.empty())
          ce |= POLLOUT;
        pfds.push_back({c.cfd, ce, 0});
        slots.emplace_back(i, true);

        short ue = 0;
        if (!c.u_eof)
          ue |= POLLIN;
        if (!c.c2s_out.empty())
          ue |= POLLOUT;
        pfds.push_back({c.ufd, ue, 0});
        slots.emplace_back(i, false);
      }

      const int rc = ::poll(pfds.data(), pfds.size(), poll_ms);
      if (rc < 0) {
        if (errno == EINTR)
          continue;
        break;
      }

      const auto after = std::chrono::steady_clock::now();
      if (pfds[0].revents & POLLIN) {
        for (;;) {
          const int cfd = ::accept(lfd_, nullptr, nullptr);
          if (cfd < 0) {
            if (errno == EINTR)
              continue;
            break;
          }
          set_no_sigpipe(cfd);
          int one = 1;
          ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
          set_nonblocking(cfd);
          const int ufd = connect_upstream_();
          if (ufd < 0) {
            ::close(cfd);
            continue;
          }
          Conn c;
          c.cfd = cfd;
          c.ufd = ufd;
          conns.push_back(std::move(c));
        }
      }

      for (size_t si = 0; si < slots.size(); ++si) {
        Conn &c = conns[slots[si].first];
        const bool is_client = slots[si].second;
        const short ev = pfds[1 + si].revents;
        if (ev == 0 || c.closed)
          continue;
        if (ev & POLLNVAL) {
          c.closed = true;
          continue;
        }
        if (is_client) {
          if (ev & (POLLIN | POLLHUP | POLLERR)) {
            for (;;) {
              const ssize_t r = ::recv(c.cfd, buf, sizeof(buf), 0);
              if (r > 0) {
                queue_c2s_(c, buf, static_cast<size_t>(r), after);
              } else if (r == 0) {
                c.c_eof = true;
                break;
              } else if (errno == EINTR) {
                continue;
              } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
              } else {
                c.c_eof = true;
                break;
              }
            }
          }
          if ((ev & POLLOUT) && !c.s2c_out.empty()) {
            const ssize_t w =
                send_nosig(c.cfd, c.s2c_out.data(), c.s2c_out.size());
            if (w > 0) {
              c.s2c_out.erase(0, static_cast<size_t>(w));
            } else if (w < 0 && errno != EINTR && errno != EAGAIN &&
                       errno != EWOULDBLOCK) {
              c.closed = true;
            }
          }
        } else {
          if (ev & (POLLIN | POLLHUP | POLLERR)) {
            for (;;) {
              const ssize_t r = ::recv(c.ufd, buf, sizeof(buf), 0);
              if (r > 0) {
                c.s2c_out.append(buf, static_cast<size_t>(r));
                if (c.is_convoy) {
                  c.s2c_convoy_bytes += static_cast<size_t>(r);
                  const int64_t total =
                      static_cast<int64_t>(c.s2c_convoy_bytes / kConvoyResponseBytes);
                  if (total > c.convoy_resps_counted) {
                    convoy_responses_.fetch_add(total - c.convoy_resps_counted,
                                                std::memory_order_release);
                    c.convoy_resps_counted = total;
                  }
                }
              } else if (r == 0) {
                c.u_eof = true;
                break;
              } else if (errno == EINTR) {
                continue;
              } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
              } else {
                c.u_eof = true;
                break;
              }
            }
          }
          if ((ev & POLLOUT) && !c.c2s_out.empty()) {
            const ssize_t w =
                send_nosig(c.ufd, c.c2s_out.data(), c.c2s_out.size());
            if (w > 0) {
              c.c2s_out.erase(0, static_cast<size_t>(w));
            } else if (w < 0 && errno != EINTR && errno != EAGAIN &&
                       errno != EWOULDBLOCK) {
              c.closed = true;
            }
          }
        }
      }

      size_t keep = 0;
      for (size_t i = 0; i < conns.size(); ++i) {
        Conn &c = conns[i];
        if (!c.closed && c.c_eof && !c.u_shut_wr && c.c2s_out.empty() &&
            c.delayed_c2s.empty()) {
          ::shutdown(c.ufd, SHUT_WR);
          c.u_shut_wr = true;
        }
        if (!c.closed && c.u_eof && !c.c_shut_wr && c.s2c_out.empty()) {
          ::shutdown(c.cfd, SHUT_WR);
          c.c_shut_wr = true;
        }
        const bool done = c.closed || (c.c_eof && c.u_eof && c.c2s_out.empty() &&
                                       c.s2c_out.empty() && c.delayed_c2s.empty());
        if (done) {
          if (c.cfd >= 0)
            ::close(c.cfd);
          if (c.ufd >= 0)
            ::close(c.ufd);
        } else {
          if (keep != i)
            conns[keep] = std::move(c);
          ++keep;
        }
      }
      conns.resize(keep);
    }

    for (Conn &c : conns) {
      if (c.cfd >= 0)
        ::close(c.cfd);
      if (c.ufd >= 0)
        ::close(c.ufd);
    }
  }

  int32_t upstream_port_ = -1;
  int32_t listen_port_ = -1;
  int lfd_ = -1;
  std::atomic<bool> drop_c2s_{false};
  std::atomic<int> report_delay_ms_{0};
  std::atomic<int64_t> convoy_responses_{0};
  std::atomic<int64_t> delayed_events_{0};
  std::atomic<bool> stop_flag_{false};
  std::atomic<bool> stopped_{false};
  std::thread worker_;
};

// Lightweight in-process collective wrapper for testing drop / delay / stuck
// collective accounting without sockets.
class FaultCommWrapper {
public:
  struct Event {
    int32_t peer = -1;
    std::string action;
    int delay_ms = 0;
  };

  void set_drop_peer(int32_t peer) {
    std::lock_guard<std::mutex> lk(mu_);
    drop_peer_ = peer;
  }

  void set_delay_ms(int ms) {
    std::lock_guard<std::mutex> lk(mu_);
    delay_ms_ = std::max(0, ms);
  }

  void set_stuck(bool stuck, int timeout_ms = 1000) {
    std::lock_guard<std::mutex> lk(mu_);
    stuck_ = stuck;
    stuck_timeout_ms_ = std::max(1, timeout_ms);
    if (!stuck) {
      released_ = true;
      cv_.notify_all();
    } else {
      released_ = false;
    }
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu_);
    released_ = true;
    cv_.notify_all();
  }

  bool invoke(int32_t peer, const std::function<void()> &fn) {
    int delay_ms = 0;
    bool stuck = false;
    int timeout_ms = 1000;
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (drop_peer_ == peer) {
        events_.push_back({peer, "drop", 0});
        return false;
      }
      delay_ms = delay_ms_;
      stuck = stuck_;
      timeout_ms = stuck_timeout_ms_;
      if (stuck) {
        events_.push_back({peer, "stuck", timeout_ms});
        const bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                     [this] { return released_ || !stuck_; });
        if (!ok)
          return false;
      }
      if (delay_ms > 0) {
        events_.push_back({peer, "delay", delay_ms});
      } else if (!stuck) {
        events_.push_back({peer, "pass", 0});
      }
    }
    if (delay_ms > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    if (fn)
      fn();
    return true;
  }

  std::vector<Event> events() const {
    std::lock_guard<std::mutex> lk(mu_);
    return events_;
  }

private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  int32_t drop_peer_ = -1;
  int delay_ms_ = 0;
  bool stuck_ = false;
  bool released_ = false;
  int stuck_timeout_ms_ = 1000;
  std::vector<Event> events_;
};

}  // namespace fault
}  // namespace tnd
