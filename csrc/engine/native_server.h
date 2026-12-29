#pragma once

// NativeServer: the serving stack of csrc/server/py_module.cpp's pybind Server,
// wired in C++ with no Python. It owns, in this order (declaration order is
// destruction order reversed, so every non-owning reference outlives its user):
//   Executor -> Tokenizer -> ChatTemplate -> EngineMetricsPage -> ServeLoop
//   -> HttpServer -> GrammarCompilerService.
//
// Every ServeLoop size comes from Executor::limits() (executor.h). The sampling
// defaults come from the checkpoint's generation_config.json, read the way
// python/tnd/generation_config.py reads it. The vocabulary width of the token
// mask is len(tokenizer), from tokenizer.json, as python/tnd/serve.py passes it.
//
// A desktop app reads the server through csrc/server/desktop_routes.h
// (/tnd/engine_info, /tnd/kv_map, /tnd/events), and the browser guard of
// HttpServer::set_browser_guard is always on.
//
// Lifecycle: construct, start(), then drain() and stop() from any thread.
// stop() is idempotent and the destructor calls it.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/engine/executor.h"
#include "csrc/server/desktop_routes.h"
#include "csrc/server/openai_schema.h"

namespace tnd {
namespace tokenize {
class Tokenizer;
}
namespace server {
class ChatTemplate;
class EngineMetricsPage;
class GrammarCompilerService;
class HttpServer;
class ServeLoop;
}  // namespace server

namespace engine {

// The process's EVENTS provider, which feeds /tnd/events (native_server.cpp).
class RequestFeed;

struct NativeServerConfig {
  // The checkpoint directory: tokenizer.json, tokenizer_config.json (chat
  // template) and generation_config.json are read from it.
  std::string model_dir;
  // The id /v1/models and every response report; empty = model_name(model_dir).
  std::string model_id;
  std::string host = "127.0.0.1";
  int port = 0;  // 0 binds an ephemeral port; port() then names it
  // The one static API key (csrc/server/static_key.h). Empty leaves every
  // route open. Never printed.
  std::string api_key;
  // Prefix caching in the scheduler, as tnd.serve's --prefix-caching default.
  bool enable_caching = true;
  // The async loop (launch k+1 before collect k), as tnd.serve's default on
  // one device. False runs launch(0) + collect(0) per step.
  bool async_loop = true;
  // Web origins ("scheme://host[:port]") whose requests pass the browser guard.
  // A request with any other Origin gets 403. On a loopback address the guard
  // also refuses a Host header that does not name this machine.
  std::vector<std::string> allowed_origins;
};

// An entry of allowed_origins that is not a bare origin.
class OriginError : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

// The last path component of the checkpoint directory: the model's name with no
// folder of this machine in it.
std::string model_name(const std::string &model_dir);

// `message` as one line that is safe to show: the first line only, with the
// model directory and every other absolute path cut to its last component.
std::string public_sentence(const std::string &message, const std::string &model_dir);

// What drain() did: began is false when the server was not serving, and then
// nothing changed. drained is true when every in-flight response was written
// before the cap (tnd::stop::kDrainGraceCapMs); `left` counts the rest.
struct DrainResult {
  bool began = false;
  bool drained = false;
  double waited_s = 0.0;
  int left = 0;
};

// The checkpoint's sampling defaults, from <model_dir>/generation_config.json,
// with python/tnd/generation_config.py's rules: only temperature, top_p, top_k,
// min_p and repetition_penalty are read; a value outside its range or equal to
// Hugging Face's neutral default is dropped; do_sample false means greedy
// (temperature 0, no top_p/top_k/min_p). A missing file gives the protocol
// defaults. *note (may be null) says what was applied, for the start-up log.
tnd::server::ServerSamplingParams read_sampling_defaults(const std::string &model_dir,
                                                         std::string *note);

// len(tokenizer) of <model_dir>/tokenizer.json: the largest id in the model's
// vocabulary and its added tokens, plus one. 0 when the file names no id.
// Throws std::runtime_error when the file cannot be read or parsed.
int32_t tokenizer_length(const std::string &model_dir);

// True for "localhost" and for an address in 127.0.0.0/8 or ::1, written plainly or as "[::1]". A name
// such as "127.example.com" is not an address and is false. The server refuses a host that is not
// loopback unless an API key is set.
bool is_loopback(const std::string &host);

class NativeServer {
public:
  // Loads the tokenizer and the chat template and builds the loop and the HTTP
  // server. Throws std::invalid_argument for a null executor, limits that cannot
  // size a loop, or a refused API key; OriginError for a bad allowed origin;
  // std::runtime_error when the tokenizer does not load.
  NativeServer(NativeServerConfig cfg, std::unique_ptr<Executor> executor);
  ~NativeServer();
  NativeServer(const NativeServer &) = delete;
  NativeServer &operator=(const NativeServer &) = delete;

  // Bind the port, publish readiness, start the driver thread and the HTTP
  // thread, then return. Throws std::runtime_error when the port does not bind,
  // std::invalid_argument when a sequence cannot fit the KV pool, and
  // std::logic_error on a second call.
  void start();
  // The bound port after start(); -1 before.
  int port() const;
  // SIGTERM's drain: /health answers 503, new inference requests are refused,
  // and this call returns when every accepted response is written or the cap
  // passes. Call stop() after it.
  DrainResult drain();
  // Stop the HTTP listener, join its thread, stop and join the driver.
  // Idempotent; any thread but the HTTP and driver threads.
  void stop();
  // Called once, on the HTTP thread, when the listener returns: after stop(),
  // or by itself after a forward failure (ServeLoop's fatal handler). Set
  // before start().
  void set_on_listener_exit(std::function<void()> fn);
  // True once the listener returned without stop() having been called: the
  // engine stopped by itself (a forward failure).
  bool failed() const { return failed_.load(std::memory_order_acquire); }

  const ExecutorLimits &limits() const { return limits_; }
  const tnd::server::ServerSamplingParams &sampling_defaults() const {
    return sampling_defaults_;
  }

private:
  // The sources of the desktop routes; each runs on an HTTP worker.
  nlohmann::ordered_json engine_info() const;
  tnd::server::KvMap kv_map() const;
  void set_last_error(std::string sentence);

  NativeServerConfig cfg_;
  std::unique_ptr<Executor> exec_;
  ExecutorLimits limits_;
  ExecutorFacts facts_;
  std::string reported_id_;
  tnd::server::ServerSamplingParams sampling_defaults_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<tnd::server::ChatTemplate> tmpl_;
  std::unique_ptr<tnd::server::EngineMetricsPage> metrics_page_;
  // Declared before loop_ and http_: both use them until they are destroyed.
  std::unique_ptr<tnd::server::RequestEventRing> events_;
  std::unique_ptr<RequestFeed> feed_;
  mutable std::mutex error_mu_;
  std::string last_error_;
  std::unique_ptr<tnd::server::ServeLoop> loop_;
  std::unique_ptr<tnd::server::HttpServer> http_;
  std::unique_ptr<tnd::server::GrammarCompilerService> grammar_compiler_;

  std::function<void()> on_listener_exit_;
  std::thread http_thread_;
  std::mutex life_mu_;  // orders start() against stop()
  bool started_ = false;
  bool stopped_ = false;
  std::atomic<bool> stop_called_{false};
  std::atomic<bool> failed_{false};
};

}  // namespace engine
}  // namespace tnd
