// qix-engine: one process that serves the OpenAI API from a model executor,
// with no Python (native_server.h, executor.h).
//
//   qix-engine --model <dir> [--host 127.0.0.1] [--port N] [--api-key-stdin]
//              [--exit-with-parent] [--allow-origin <origin>]...
//
// --port 0 (the default) binds an ephemeral port.
//
// Stdout carries one JSON object per line, for a parent process:
//   {"event":"loading","progress":0.40}  weight bytes placed over total, 0 to 1,
//                                        never decreasing; 1.00 before listening
//   {"event":"listening","host":"...","port":N}  the port it got
//   {"event":"error","message":"..."}    the start failed (also on stderr)
// Nothing listens while the weights load.
//
// The browser guard is always on: a request with an Origin header gets 403
// unless --allow-origin names that origin, and on a loopback address so does a
// Host header that does not name this machine.
//
// The API key is never an argument (a process list shows arguments): it comes
// from the first line of stdin with --api-key-stdin, else from QIX_API_KEY.
// With neither, every route is open.
//
// SIGTERM and SIGINT drain: in-flight requests finish (up to
// tnd::stop::kDrainGraceCapMs), new ones are refused, then the process exits 0.
// --exit-with-parent does the same when the parent process exits (kqueue
// EVFILT_PROC NOTE_EXIT). Exit 1: the start failed, or the engine stopped by
// itself (a forward failure). Exit 2: a bad command line; a bad --allow-origin
// is found only after the model has loaded.

#include <sys/event.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/engine/executor.h"
#include "csrc/engine/native_server.h"
#include "csrc/server/static_key_rules.h"

namespace {

constexpr uintptr_t kListenerExitIdent = 1;  // EVFILT_USER: the HTTP listener returned

void usage(FILE *f) {
  std::fprintf(f,
               "usage: qix-engine --model <dir> [--host <addr>] [--port <n>] [--api-key-stdin] "
               "[--exit-with-parent] [--allow-origin <origin>]...\n"
               "  --model <dir>       checkpoint directory (tokenizer.json, config files, weights)\n"
               "  --host <addr>       listen address (default 127.0.0.1)\n"
               "  --port <n>          listen port; 0 binds an ephemeral port (default 0)\n"
               "  --api-key-stdin     read the API key from the first line of stdin\n"
               "                      (else QIX_API_KEY; never an argument)\n"
               "  --exit-with-parent  drain and exit when the parent process exits\n"
               "  --allow-origin <o>  accept requests from this web origin, scheme://host[:port];\n"
               "                      may be repeated (default: none)\n");
}

struct Args {
  std::string model, host = "127.0.0.1";
  int port = 0;
  bool key_stdin = false, exit_with_parent = false;
  std::vector<std::string> allowed_origins;
};

// The "loading" lines: two decimals, at most one line in 100 ms, the last one always.
class LoadingLines {
public:
  void operator()(double progress) {
    const int percent = static_cast<int>(progress * 100.0);
    const auto now = std::chrono::steady_clock::now();
    if (percent <= printed_) return;
    if (percent < 100 && printed_ >= 0 && now - at_ < std::chrono::milliseconds(100)) return;
    printed_ = percent;
    at_ = now;
    std::printf("{\"event\":\"loading\",\"progress\":%.2f}\n", percent / 100.0);
    std::fflush(stdout);
  }

private:
  int printed_ = -1;
  std::chrono::steady_clock::time_point at_;
};

// A start that failed, on stdout for the parent. No path leaves this process.
void print_error_event(const std::string &what, const std::string &why, const std::string &model_dir) {
  std::string message = what + ": " + tnd::engine::public_sentence(why, model_dir);
  if (message.back() != '.') message += '.';
  const nlohmann::ordered_json line = {{"event", "error"}, {"message", message}};
  std::printf("%s\n",
              line.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace).c_str());
  std::fflush(stdout);
}

// 0 on success, 2 on a bad command line (the message is printed).
int parse_args(int argc, char **argv, Args *a) {
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto value = [&](std::string *out) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "qix-engine: %s needs a value\n", f.c_str());
        return false;
      }
      *out = argv[++i];
      return true;
    };
    std::string v;
    if (f == "--model") {
      if (!value(&a->model)) return 2;
    } else if (f == "--host") {
      if (!value(&a->host)) return 2;
    } else if (f == "--port") {
      if (!value(&v)) return 2;
      char *end = nullptr;
      errno = 0;
      const long p = std::strtol(v.c_str(), &end, 10);
      if (errno != 0 || end == v.c_str() || *end != '\0' || p < 0 || p > 65535) {
        std::fprintf(stderr, "qix-engine: --port must be an integer in [0, 65535], got '%s'\n",
                     v.c_str());
        return 2;
      }
      a->port = static_cast<int>(p);
    } else if (f == "--api-key-stdin") {
      a->key_stdin = true;
    } else if (f == "--exit-with-parent") {
      a->exit_with_parent = true;
    } else if (f == "--allow-origin") {
      if (!value(&v)) return 2;
      a->allowed_origins.push_back(v);
    } else if (f == "--api-key" || f.rfind("--api-key=", 0) == 0) {
      std::fprintf(stderr,
                   "qix-engine: the API key is never taken from an argument; use "
                   "--api-key-stdin or %s\n",
                   tnd::server::kApiKeyEnv);
      return 2;
    } else if (f == "-h" || f == "--help") {
      usage(stdout);
      std::exit(0);
    } else {
      std::fprintf(stderr, "qix-engine: unknown argument '%s'\n", f.c_str());
      usage(stderr);
      return 2;
    }
  }
  if (a->model.empty()) {
    std::fprintf(stderr, "qix-engine: --model is required\n");
    usage(stderr);
    return 2;
  }
  return 0;
}

// The key from stdin's first line or QIX_API_KEY. Returns false with *error set
// when the source is given but empty. The error never quotes the key.
bool read_api_key(bool from_stdin, std::string *key, std::string *error) {
  if (from_stdin) {
    std::string line;
    if (!std::getline(std::cin, line)) {
      *error = "--api-key-stdin: stdin closed before a key line";
      return false;
    }
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) {
      *error = "--api-key-stdin: the first line of stdin is empty";
      return false;
    }
    *key = line;
    return true;
  }
  if (const char *e = std::getenv(tnd::server::kApiKeyEnv); e != nullptr) {
    if (*e == '\0') {
      *error = tnd::server::kApiKeyEnvEmpty;
      return false;
    }
    *key = e;
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  // Taken first: a parent that dies later reparents this process, and
  // getppid() then no longer names it.
  const pid_t parent = getppid();

  Args args;
  if (const int rc = parse_args(argc, argv, &args); rc != 0) return rc;

  tnd::engine::NativeServerConfig cfg;
  cfg.model_dir = args.model;
  cfg.host = args.host;
  cfg.port = args.port;
  cfg.allowed_origins = args.allowed_origins;
  std::string error;
  if (!read_api_key(args.key_stdin, &cfg.api_key, &error)) {
    std::fprintf(stderr, "qix-engine: %s\n", error.c_str());
    return 2;
  }
  if (!tnd::engine::is_loopback(cfg.host) && cfg.api_key.empty()) {
    std::fprintf(stderr, "qix-engine: --host %s is reachable from other machines, so it needs an API key "
                         "(--api-key-stdin or QIX_API_KEY)\n", cfg.host.c_str());
    return 2;
  }

  // One kqueue waits for every way the process ends: a signal, the parent's
  // exit, and the listener returning by itself.
  const int kq = kqueue();
  if (kq < 0) {
    std::fprintf(stderr, "qix-engine: kqueue: %s\n", std::strerror(errno));
    return 1;
  }
  // EVFILT_SIGNAL sees a signal even when it is ignored; ignoring it keeps the
  // default action (exit without a drain) from running.
  std::signal(SIGTERM, SIG_IGN);
  std::signal(SIGINT, SIG_IGN);
  std::signal(SIGPIPE, SIG_IGN);  // a closed client socket must not end the process
  struct kevent ev[3];
  EV_SET(&ev[0], SIGTERM, EVFILT_SIGNAL, EV_ADD, 0, 0, nullptr);
  EV_SET(&ev[1], SIGINT, EVFILT_SIGNAL, EV_ADD, 0, 0, nullptr);
  EV_SET(&ev[2], kListenerExitIdent, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
  if (kevent(kq, ev, 3, nullptr, 0, nullptr) < 0) {
    std::fprintf(stderr, "qix-engine: kevent: %s\n", std::strerror(errno));
    return 1;
  }

  bool parent_gone = false;
  if (args.exit_with_parent) {
    // The race: the parent can exit before the watch is registered. A parent
    // already gone shows as pid 1 (launchd adopted us), as ESRCH from the
    // registration, or as a getppid() that changed after it.
    if (parent <= 1) {
      parent_gone = true;
    } else {
      struct kevent pe;
      EV_SET(&pe, parent, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, nullptr);
      if (kevent(kq, &pe, 1, nullptr, 0, nullptr) < 0) {
        if (errno != ESRCH) {
          std::fprintf(stderr, "qix-engine: --exit-with-parent: kevent: %s\n",
                       std::strerror(errno));
          return 1;
        }
        parent_gone = true;
      } else if (getppid() != parent) {
        parent_gone = true;
      }
    }
    if (parent_gone) {
      std::fprintf(stderr, "qix-engine: --exit-with-parent: the parent (pid %d) already exited\n",
                   static_cast<int>(parent));
      return 0;
    }
  }

  LoadingLines loading;
  auto executor = tnd::engine::make_executor(args.model, &error, std::ref(loading));
  if (!executor) {
    std::fprintf(stderr, "qix-engine: %s\n", error.c_str());
    // The executor starts its reason with the directory; the sentence needs it once at most.
    const std::string prefix = args.model + ": ";
    print_error_event("The model did not load",
                      error.rfind(prefix, 0) == 0 ? error.substr(prefix.size()) : error, args.model);
    return 1;
  }

  std::unique_ptr<tnd::engine::NativeServer> server;
  try {
    server = std::make_unique<tnd::engine::NativeServer>(cfg, std::move(executor));
    server->set_on_listener_exit([kq] {
      struct kevent t;
      EV_SET(&t, kListenerExitIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
      (void)kevent(kq, &t, 1, nullptr, 0, nullptr);
    });
    server->start();
  } catch (const tnd::engine::OriginError &) {
    std::fprintf(stderr,
                 "qix-engine: --allow-origin takes a whole origin, scheme://host or "
                 "scheme://host:port, with no path and no '*'\n");
    return 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "qix-engine: %s\n", e.what());
    print_error_event("The engine did not start", e.what(), args.model);
    return 1;
  }
  std::printf("{\"event\":\"listening\",\"host\":\"%s\",\"port\":%d}\n", cfg.host.c_str(),
              server->port());
  std::fflush(stdout);
  std::fprintf(stderr, "[qix-engine] listening on %s:%d\n", cfg.host.c_str(), server->port());

  const char *why = nullptr;
  bool drain = true;
  for (;;) {
    struct kevent got;
    const int n = kevent(kq, nullptr, 0, &got, 1, nullptr);
    if (n < 0) {
      if (errno == EINTR) continue;
      std::fprintf(stderr, "qix-engine: kevent wait: %s\n", std::strerror(errno));
      why = "the event wait failed";
      drain = false;
      break;
    }
    if (n == 0) continue;
    if (got.filter == EVFILT_SIGNAL) {
      why = got.ident == SIGTERM ? "SIGTERM" : "SIGINT";
      break;
    }
    if (got.filter == EVFILT_PROC) {
      why = "the parent process exited";
      break;
    }
    if (got.filter == EVFILT_USER) {
      why = "the HTTP listener stopped";
      drain = false;
      break;
    }
  }

  int rc = 0;
  if (drain) {
    const tnd::engine::DrainResult d = server->drain();
    if (!d.began)
      std::fprintf(stderr, "[qix-engine] %s: no drain (the server was not serving)\n", why);
    else if (d.drained)
      std::fprintf(stderr, "[qix-engine] %s: every in-flight request finished in %.2f s\n", why,
                   d.waited_s);
    else
      std::fprintf(stderr,
                   "[qix-engine] %s: %d request(s) still in flight after %.2f s (the drain cap); "
                   "aborting them\n",
                   why, d.left, d.waited_s);
  } else {
    std::fprintf(stderr, "[qix-engine] %s; stopping\n", why);
  }
  const bool failed = server->failed();
  server->stop();
  server.reset();
  if (failed) {
    std::fprintf(stderr, "qix-engine: the engine stopped by itself (a forward failure)\n");
    rc = 1;
  } else if (!drain) {
    rc = 1;
  }
  close(kq);
  return rc;
}
