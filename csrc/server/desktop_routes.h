#pragma once

// What a desktop app on the same machine reads from this server, and the check
// that keeps web pages out. Everything here is off until the owner installs it
// (HttpServer::set_desktop_routes, HttpServer::set_browser_guard): a server that
// installs neither registers the same routes and answers the same bytes as before.
//
// Routes, all GET, all behind the API key:
//   /tnd/engine_info  one JSON object, from DesktopRoutes::engine_info
//   /tnd/kv_map       {"total":n,"block_tokens":n,"runs":[["used",120],["cached",64],["free",9]]}
//   /tnd/events       SSE, one `data: {...}` line per RequestEvent (event_json)
//
// No route carries prompt text, reply text, a file path or the API key.

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace tnd {
namespace server {

enum class RequestPhase { kQueued, kPrefill, kDecode, kDone, kFailed };

inline const char *phase_name(RequestPhase p) {
  switch (p) {
    case RequestPhase::kQueued: return "queued";
    case RequestPhase::kPrefill: return "prefill";
    case RequestPhase::kDecode: return "decode";
    case RequestPhase::kDone: return "done";
    case RequestPhase::kFailed: return "failed";
  }
  return "failed";
}

// One step in a request's life. A count of -1 means "not known here" and is
// left out of the JSON: a reader never sees an invented zero.
struct RequestEvent {
  uint64_t seq = 0;  // set by RequestEventRing::push; a gap means events were dropped
  uint64_t id = 0;   // the serve loop's request id
  RequestPhase phase = RequestPhase::kQueued;
  double t = 0.0;             // seconds since the engine started, steady clock
  int64_t prompt_tokens = -1;
  int64_t cached_tokens = -1; // prompt tokens taken from the prefix cache
  int64_t output_tokens = -1;
};

inline nlohmann::ordered_json event_json(const RequestEvent &e) {
  nlohmann::ordered_json j = {
      {"seq", e.seq}, {"id", e.id}, {"phase", phase_name(e.phase)}, {"t", e.t}};
  if (e.prompt_tokens >= 0) j["prompt"] = e.prompt_tokens;
  if (e.cached_tokens >= 0) j["cached"] = e.cached_tokens;
  if (e.prompt_tokens >= 0 && e.cached_tokens >= 0) j["fresh"] = e.prompt_tokens - e.cached_tokens;
  if (e.output_tokens >= 0) j["output"] = e.output_tokens;
  return j;
}

// The last `capacity` events. push() never waits for a reader: a full ring drops
// its oldest event. Any thread may push or read.
class RequestEventRing {
public:
  explicit RequestEventRing(size_t capacity) : capacity_(capacity == 0 ? 1 : capacity) {}

  void push(RequestEvent e) {
    {
      std::lock_guard<std::mutex> g(mu_);
      if (closed_) return;
      e.seq = ++last_seq_;
      if (ring_.size() == capacity_) ring_.pop_front();
      ring_.push_back(e);
    }
    cv_.notify_all();
  }

  // Appends every held event with seq > after to *out, waiting up to `wait` for
  // the first one. False once the ring is closed and nothing is left to read.
  bool read_after(uint64_t after, std::chrono::milliseconds wait, std::vector<RequestEvent> *out) {
    std::unique_lock<std::mutex> g(mu_);
    cv_.wait_for(g, wait, [&] { return closed_ || last_seq_ > after; });
    for (const RequestEvent &e : ring_)
      if (e.seq > after) out->push_back(e);
    return !(closed_ && out->empty());
  }

  // Ends every reader; later pushes are ignored. Call before HttpServer::stop().
  void close() {
    {
      std::lock_guard<std::mutex> g(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

private:
  const size_t capacity_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<RequestEvent> ring_;
  uint64_t last_seq_ = 0;
  bool closed_ = false;
};

enum class BlockState : uint8_t { kFree = 0, kCached = 1, kUsed = 2 };

inline const char *block_state_name(BlockState s) {
  return s == BlockState::kUsed ? "used" : s == BlockState::kCached ? "cached" : "free";
}

// The KV pool in block order, run-length encoded.
struct KvMap {
  int64_t total = 0;
  int64_t block_tokens = 0;
  std::vector<std::pair<BlockState, int64_t>> runs;
};

inline nlohmann::ordered_json kv_map_json(const KvMap &m) {
  nlohmann::ordered_json runs = nlohmann::ordered_json::array();
  for (const auto &[state, n] : m.runs)
    runs.push_back(nlohmann::ordered_json::array({block_state_name(state), n}));
  return {{"total", m.total}, {"block_tokens", m.block_tokens}, {"runs", std::move(runs)}};
}

// The owner's sources. Each function runs on an HTTP worker thread and must be
// safe beside the serve loop. `events` is non-owning and outlives the server.
struct DesktopRoutes {
  std::function<nlohmann::ordered_json()> engine_info;
  std::function<KvMap()> kv_map;
  RequestEventRing *events = nullptr;
};

}  // namespace server
}  // namespace tnd
