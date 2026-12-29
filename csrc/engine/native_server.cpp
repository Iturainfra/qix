// NativeServer: py_module.cpp's Server wiring with no Python (native_server.h).
#include "csrc/engine/native_server.h"

#include <arpa/inet.h>
#include <mach/mach.h>
#include <netinet/in.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/plugin_host/events.h"
#include "csrc/plugin_host/plugin_host.h"
#include "csrc/serve_auto/stop_deadlines.h"
#include "csrc/server/chat_template.h"
#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/http_server.h"
#include "csrc/server/log_tags.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/work_budget_binding.h"
#include "csrc/tokenize/tokenizer.h"
#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"

namespace tnd {
namespace engine {

using nlohmann::json;
using tnd::server::BlockState;
using tnd::server::RequestEvent;
using tnd::server::RequestPhase;
using tnd::server::ServerSamplingParams;

// BlockManager::block_states writes these values.
static_assert(static_cast<int>(BlockState::kFree) == 0 && static_cast<int>(BlockState::kCached) == 1 &&
              static_cast<int>(BlockState::kUsed) == 2);

std::string limits_problem(const ExecutorLimits &l) {
  auto need = [](const char *name, int64_t v) -> std::string {
    return v > 0 ? std::string() : std::string(name) + " is " + std::to_string(v) + ", must be > 0";
  };
  for (const auto &[name, v] :
       {std::pair<const char *, int64_t>{"vocab_size", l.vocab_size},
        {"block_size", l.block_size},
        {"num_blocks", l.num_blocks},
        {"max_rows", l.max_rows},
        {"max_tokens_per_step", l.max_tokens_per_step},
        {"max_seq_len", l.max_seq_len}}) {
    const std::string why = need(name, v);
    if (!why.empty()) return "executor limits: " + why;
  }
  if (l.max_tokens_per_step < l.max_rows)
    return "executor limits: max_tokens_per_step (" + std::to_string(l.max_tokens_per_step) +
           ") is below max_rows (" + std::to_string(l.max_rows) +
           "): a step of max_rows decode rows would not fit";
  return {};
}

namespace {

std::string read_file(const std::string &path, bool *exists) {
  std::ifstream f(path, std::ios::binary);
  if (exists != nullptr) *exists = static_cast<bool>(f);
  if (!f) return {};
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool finite_number(const json &v) {
  return v.is_number() && !v.is_boolean() && std::isfinite(v.get<double>());
}

// python/tnd/generation_config.py _range_failure, key for key.
bool in_range(const std::string &k, const json &v) {
  if (k == "top_k") {
    if (!v.is_number_integer()) return false;
    const int64_t x = v.get<int64_t>();
    return x == -1 || x >= 1;
  }
  if (!finite_number(v)) return false;
  const double x = v.get<double>();
  if (k == "temperature") return x >= 0.0;
  if (k == "top_p") return x > 0.0 && x <= 1.0;
  if (k == "min_p") return x >= 0.0 && x <= 1.0;
  if (k == "repetition_penalty") return x > 0.0;
  return true;
}

// Hugging Face's own no-op defaults (HF_NEUTRAL_DEFAULTS): a file carrying one
// says nothing. min_p has none.
bool hf_neutral(const std::string &k, const json &v) {
  if (k == "temperature" || k == "top_p" || k == "repetition_penalty")
    return v.get<double>() == 1.0;
  if (k == "top_k") return v.get<int64_t>() == 50;
  return false;
}

}  // namespace

ServerSamplingParams read_sampling_defaults(const std::string &model_dir, std::string *note) {
  ServerSamplingParams d;
  const std::string path = model_dir + "/generation_config.json";
  bool exists = false;
  const std::string text = read_file(path, &exists);
  if (!exists) {
    if (note) *note = "no generation_config.json: protocol defaults";
    return d;
  }
  json raw;
  try {
    raw = json::parse(text);
  } catch (const std::exception &e) {
    if (note) *note = path + " is not JSON (" + e.what() + "): protocol defaults";
    return d;
  }
  if (!raw.is_object()) {
    if (note) *note = path + " is not a JSON object: protocol defaults";
    return d;
  }
  std::string applied, dropped;
  auto add = [](std::string &s, const std::string &k, const json &v) {
    s += (s.empty() ? "" : ", ") + k + "=" + v.dump();
  };
  bool any = false;
  bool has_top_p = false, has_top_k = false, has_min_p = false;
  for (const char *key : {"temperature", "top_p", "top_k", "min_p", "repetition_penalty"}) {
    const std::string k = key;
    if (!raw.contains(k) || raw[k].is_null()) continue;
    const json &v = raw[k];
    if (!in_range(k, v)) {
      add(dropped, k, v);
      continue;
    }
    if (hf_neutral(k, v)) continue;
    any = true;
    add(applied, k, v);
    if (k == "temperature") d.temperature = v.get<float>();
    if (k == "top_p") d.top_p = v.get<float>(), has_top_p = true;
    if (k == "top_k") d.top_k = v.get<int>(), has_top_k = true;
    if (k == "min_p") d.min_p = v.get<float>(), has_min_p = true;
    if (k == "repetition_penalty") d.repetition_penalty = v.get<float>();
  }
  if (raw.contains("do_sample")) {
    const json &s = raw["do_sample"];
    if (!s.is_boolean()) {
      add(dropped, "do_sample", s);
    } else if (!s.get<bool>()) {
      // Greedy: temperature 0, and top_p / top_k / min_p do not travel.
      if (has_top_p) d.top_p = 1.0f;
      if (has_top_k) d.top_k = -1;
      if (has_min_p) d.min_p = 0.0f;
      d.temperature = 0.0f;
      any = true;
      applied = "do_sample=false (greedy, temperature 0)";
      if (d.repetition_penalty != 1.0f)
        applied += ", repetition_penalty=" + std::to_string(d.repetition_penalty);
    }
  }
  if (note) {
    *note = any ? path + ": " + applied : path + ": no overrides";
    if (!dropped.empty()) *note += "; ignored (out of range): " + dropped;
  }
  return d;
}

int32_t tokenizer_length(const std::string &model_dir) {
  const std::string path = model_dir + "/tokenizer.json";
  bool exists = false;
  const std::string text = read_file(path, &exists);
  if (!exists) throw std::runtime_error("cannot read " + path);
  json t;
  try {
    t = json::parse(text);
  } catch (const std::exception &e) {
    throw std::runtime_error(path + " is not JSON: " + e.what());
  }
  int64_t top = -1;
  if (t.contains("model") && t["model"].is_object() && t["model"].contains("vocab")) {
    const json &v = t["model"]["vocab"];
    if (v.is_object()) {
      for (const auto &kv : v.items())
        if (kv.value().is_number_integer()) top = std::max<int64_t>(top, kv.value().get<int64_t>());
    } else if (v.is_array()) {
      top = static_cast<int64_t>(v.size()) - 1;  // Unigram: ids are list positions
    }
  }
  if (t.contains("added_tokens") && t["added_tokens"].is_array())
    for (const json &a : t["added_tokens"])
      if (a.is_object() && a.contains("id") && a["id"].is_number_integer())
        top = std::max<int64_t>(top, a["id"].get<int64_t>());
  if (top + 1 > INT32_MAX) throw std::runtime_error(path + ": a token id does not fit int32");
  return static_cast<int32_t>(top + 1);
}

std::string model_name(const std::string &model_dir) {
  std::error_code ec;
  std::filesystem::path p = std::filesystem::absolute(model_dir, ec);
  if (ec) p = model_dir;
  p = p.lexically_normal();
  if (!p.has_filename()) p = p.parent_path();  // "dir/" and "dir/."
  return p.filename().string();
}

std::string public_sentence(const std::string &message, const std::string &model_dir) {
  std::string out = message.substr(0, message.find('\n'));
  // The model directory first, in each spelling: it can hold spaces.
  std::error_code ec;
  std::vector<std::string> spellings = {model_dir,
                                        std::filesystem::absolute(model_dir, ec).lexically_normal().string(),
                                        std::filesystem::canonical(model_dir, ec).string()};
  std::sort(spellings.begin(), spellings.end(),
            [](const std::string &a, const std::string &b) { return a.size() > b.size(); });
  const std::string name = model_name(model_dir);
  for (const std::string &from : spellings) {
    if (from.find('/') == std::string::npos) continue;  // a bare name is what we show anyway
    for (size_t at = 0; (at = out.find(from, at)) != std::string::npos; at += name.size())
      out.replace(at, from.size(), name);
  }
  // Then every other absolute path, cut to its last component.
  const auto opens = [&](size_t i) { return i == 0 || std::strchr(" '\"(=:", out[i - 1]) != nullptr; };
  for (size_t i = 0; i < out.size(); ++i) {
    if ((out[i] != '/' && out[i] != '~') || !opens(i)) continue;
    size_t end = out.find_first_of(" '\"),;:", i);
    if (end == std::string::npos) end = out.size();
    const size_t slash = out.rfind('/', end - 1);
    if (slash != std::string::npos && slash >= i) out.erase(i, slash + 1 - i);
  }
  return out;
}

// Each request's life, for /tnd/events. This is qix-engine's EVENTS provider
// (csrc/plugin_host/events.h): the serve loop already writes a record when a
// request is first placed, gets its first token and ends, and the HTTP side
// writes its token counts and outcome once the response is done. The pump thread
// here is the only writer of the RequestEventRing, so the driver thread never
// takes the ring's lock: its records go through the lock-free lossy ring.
// Not reported: `queued` (nothing is written at submit) and the prompt count
// before the request ends (no record carries it earlier).
class RequestFeed {
public:
  RequestFeed(tnd::server::RequestEventRing *ring, int32_t max_rows, std::function<void()> on_error)
      : ring_(ring), on_error_(std::move(on_error)) {
    seen_before_.reserve(static_cast<size_t>(max_rows));
    seen_now_.reserve(static_cast<size_t>(max_rows));
    provider_.struct_size = sizeof(provider_);
    provider_.subscribe_mask = TND_EV_SUBSCRIBE(TND_EV_OPERATIONS) | TND_EV_SUBSCRIBE(TND_EV_USAGE);
    // Never makes a writer wait. A full USAGE share refuses the request (503).
    provider_.no_loss_overflow = TND_EV_OVERFLOW_FAIL_CLOSED;
    // The longest period the host allows: it caps this from the running config.
    provider_.drain_period_steps = UINT32_MAX;
    provider_.drain = &RequestFeed::drain;
  }
  ~RequestFeed() {
    stop();
    detach();
  }
  RequestFeed(const RequestFeed &) = delete;
  RequestFeed &operator=(const RequestFeed &) = delete;

  // Takes the process's EVENTS queues; false when another provider holds them.
  // Before the listener sizes them and the serve loop starts.
  bool attach() {
    auto &bus = tnd::plugin_host::EventBus::get();
    for (uint32_t c = 0; c < TND_EV_N_CLASSES; ++c)
      if (bus.on(c)) return false;
    bus.attach(&provider_, this);
    attached_ = true;
    return true;
  }
  // `t` of every event counts from this call. Before the serve loop starts.
  void start() {
    start_ns_ = tnd::server::now_ns();
    if (!attached_) return;
    pump_ = std::thread([this] {
      // The desktop app repaints at most 10 times a second. Whether the
      // driver's ring can fill between two pumps is UNMEASURED; a record it
      // drops is reported on stderr.
      constexpr auto kPumpEvery = std::chrono::milliseconds(100);
      std::unique_lock<std::mutex> lk(mu_);
      for (bool last = false; !last;) {
        last = cv_.wait_for(lk, kPumpEvery, [this] { return stop_; });
        lk.unlock();
        tnd::plugin_host::EventBus::get().pump(0);
        lk.lock();
      }
    });
  }
  // Ends the pump thread after one last pump.
  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (pump_.joinable()) pump_.join();
  }
  // Only once no thread can write an event.
  void detach() {
    if (!attached_) return;
    tnd::plugin_host::EventBus::get().attach(nullptr, nullptr);
    attached_ = false;
  }

  // Driver thread, before a step is launched: names each row that was not in
  // the step before, with the tokens it did not have to compute (the position of
  // its first token). The pump keeps the first such record of a request, which
  // is its first placement.
  void note_batch(const tnd::BatchAssembler::AssembledBatch &b) {
    if (!attached_) return;
    seen_now_.assign(b.req_ids, b.req_ids + b.num_reqs);
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      const uint64_t id = seen_now_[static_cast<size_t>(i)];
      if (std::find(seen_before_.begin(), seen_before_.end(), id) != seen_before_.end()) continue;
      const int64_t cached = b.positions[b.query_start_loc[i]];
      tnd::plugin_host::EventBus::get().op(kRowSeen, id, 0, tnd::server::now_ns(), &cached,
                                           sizeof cached);
    }
    seen_before_.swap(seen_now_);
  }

private:
  // An OPERATIONS code of the engine's own range that only this consumer reads.
  static constexpr uint32_t kRowSeen = TND_EV_MAKE(TND_EV_OPERATIONS, 0x100u);

  struct Live {             // a request between its first record and its end
    uint64_t placed_ns = 0;  // TND_EV_OP_START
    uint64_t finish_ns = 0;  // TND_EV_OP_FINISH
    int64_t cached = -1;
    bool prefill_sent = false;
  };

  static void drain(void *ctx, const tnd_event *ev, size_t n, uint32_t stride,
                    const uint64_t *dropped, size_t n_classes) {
    try {
      static_cast<RequestFeed *>(ctx)->take(ev, n, stride, dropped, n_classes);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[qix-engine] request events: %s\n", e.what());
    }
  }

  void take(const tnd_event *ev, size_t n, uint32_t stride, const uint64_t *dropped,
            size_t n_classes) {
    // A batch holds the HTTP side's records first. The driver wrote a request's
    // records before its response ended, so they are all here: read them first.
    // The events then go out in time order. An end whose response finished after
    // an earlier pump can still follow a later event: `t` says when, `seq` only
    // the order of sending.
    for (size_t i = 0; i < n; ++i) {
      const tnd_event &e = *tnd_event_at(ev, stride, i);
      if (TND_EV_CLASS(e.kind) == TND_EV_OPERATIONS) from_driver(e);
    }
    for (size_t i = 0; i < n; ++i) {
      const tnd_event &e = *tnd_event_at(ev, stride, i);
      if (e.kind == TND_EV_USAGE_RECORD) finished(e);
    }
    std::stable_sort(batch_.begin(), batch_.end(),
                     [](const RequestEvent &a, const RequestEvent &b) { return a.t < b.t; });
    for (const RequestEvent &e : batch_) ring_->push(e);
    batch_.clear();
    if (n_classes > TND_EV_OPERATIONS && dropped[TND_EV_OPERATIONS] != dropped_) {
      dropped_ = dropped[TND_EV_OPERATIONS];
      std::fprintf(stderr,
                   "[qix-engine] request events: %llu record(s) dropped so far; /tnd/events has "
                   "gaps\n",
                   static_cast<unsigned long long>(dropped_));
    }
  }

  double seconds(uint64_t ns) const { return ns > start_ns_ ? (ns - start_ns_) * 1e-9 : 0.0; }

  void push(uint64_t id, RequestPhase phase, uint64_t ns, int64_t prompt, int64_t cached,
            int64_t output) {
    RequestEvent e;
    e.id = id;
    e.phase = phase;
    e.t = seconds(ns);
    e.prompt_tokens = prompt;
    e.cached_tokens = cached;
    e.output_tokens = output;
    batch_.push_back(e);
  }

  // The serve loop stamps its records with now_ns(), and so does note_batch.
  void from_driver(const tnd_event &e) {
    if (e.kind == TND_EV_OP_START) {
      live_[e.req_id].placed_ns = e.ts_ns;
    } else if (e.kind == kRowSeen) {
      const auto it = live_.find(e.req_id);
      if (it == live_.end() || it->second.prefill_sent) return;
      std::memcpy(&it->second.cached, e.payload, sizeof it->second.cached);
      it->second.prefill_sent = true;
      push(e.req_id, RequestPhase::kPrefill, it->second.placed_ns, -1, it->second.cached, -1);
    } else if (e.kind == TND_EV_OP_FIRST_TOKEN) {
      push(e.req_id, RequestPhase::kDecode, e.ts_ns, -1, live_[e.req_id].cached, -1);
    } else if (e.kind == TND_EV_OP_FINISH) {
      live_[e.req_id].finish_ns = e.ts_ns;
    }
  }

  // The one record of a request whose response is over (admission.h, tnd_usage).
  void finished(const tnd_event &e) {
    tnd_usage u{};
    std::memcpy(&u, e.payload, sizeof u);
    Live r;
    if (const auto it = live_.find(e.req_id); it != live_.end()) {
      r = it->second;
      live_.erase(it);
    }
    // The record says 0 both for "nothing cached" and for "never placed".
    int64_t cached = r.cached;
    if (u.cached_prompt_tokens > 0) cached = u.cached_prompt_tokens;
    const bool ok = u.finish_reason == TND_FINISH_STOP || u.finish_reason == TND_FINISH_LENGTH;
    push(e.req_id, ok ? RequestPhase::kDone : RequestPhase::kFailed,
         r.finish_ns != 0 ? r.finish_ns : tnd::server::now_ns(), u.prompt_tokens, cached,
         u.completion_tokens);
    if (u.finish_reason == TND_FINISH_ERROR && on_error_) on_error_();
  }

  tnd::server::RequestEventRing *const ring_;
  const std::function<void()> on_error_;
  tnd_events_v1 provider_{};
  bool attached_ = false;  // written before the driver thread exists and after it is gone
  uint64_t start_ns_ = 0;
  std::vector<uint64_t> seen_before_, seen_now_;  // driver thread
  std::unordered_map<uint64_t, Live> live_;       // pump thread
  std::vector<RequestEvent> batch_;               // pump thread: one pump's events
  uint64_t dropped_ = 0;                          // pump thread
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread pump_;
};

namespace {
// The requests whose events the ring holds: the desktop app keeps 500 requests in
// memory, and one request sends at most three events (prefill, decode, done or failed). A later reader gets no more
// than the app would keep.
constexpr size_t kEventRingCapacity = 500 * 3;

// The memory macOS charges this process with now (Activity Monitor's "Memory"); 0 when unknown.
uint64_t physical_footprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) !=
      KERN_SUCCESS)
    return 0;
  return info.phys_footprint;
}
}  // namespace

bool is_loopback(const std::string &host) {
  if (host == "localhost") return true;
  std::string h = host;
  if (h.size() > 2 && h.front() == '[' && h.back() == ']') h = h.substr(1, h.size() - 2);
  in_addr v4{};
  if (inet_pton(AF_INET, h.c_str(), &v4) == 1) return (ntohl(v4.s_addr) >> 24) == 127;  // 127.0.0.0/8
  in6_addr v6{};
  return inet_pton(AF_INET6, h.c_str(), &v6) == 1 && IN6_IS_ADDR_LOOPBACK(&v6);
}

NativeServer::NativeServer(NativeServerConfig cfg, std::unique_ptr<Executor> executor)
    : cfg_(std::move(cfg)), exec_(std::move(executor)) {
  using namespace tnd::server;
  if (!exec_) throw std::invalid_argument("NativeServer needs an executor");
  limits_ = exec_->limits();
  if (const std::string why = limits_problem(limits_); !why.empty())
    throw std::invalid_argument(why);
  facts_ = exec_->facts();
  events_ = std::make_unique<RequestEventRing>(kEventRingCapacity);
  feed_ = std::make_unique<RequestFeed>(events_.get(), limits_.max_rows, [this] {
    set_last_error("The engine ended a request with an error.");
  });

  if (!is_loopback(cfg_.host) && cfg_.api_key.empty())
    throw std::invalid_argument("the host " + cfg_.host + " is not a loopback address and no API key is set");
  tok_ = tnd::tokenize::Tokenizer::from_pretrained(cfg_.model_dir);
  if (!tok_) throw std::runtime_error("the tokenizer in " + cfg_.model_dir + " did not load");
  const int32_t tok_len = tokenizer_length(cfg_.model_dir);
  // The token mask is tok_len bits a row: a tokenizer wider than the head names ids the model cannot
  // produce, and an id near 2^31 would cost 256 MiB a row.
  if (tok_len > limits_.vocab_size)
    throw std::invalid_argument("the tokenizer has " + std::to_string(tok_len) + " ids, more than the model's " +
                                std::to_string(limits_.vocab_size) + " logits");

  std::string why;
  tmpl_ = std::make_unique<ChatTemplate>(chat_template_for(*tok_, &why));
  std::fprintf(stderr, "[qix-engine] chat renderer: %s (%s)\n",
               ChatTemplate::format_name(tmpl_->format()), why.c_str());

  std::string defaults_note;
  sampling_defaults_ = read_sampling_defaults(cfg_.model_dir, &defaults_note);
  std::fprintf(stderr, "[qix-engine] sampling defaults: %s\n", defaults_note.c_str());

  tnd::tokenize::Tokenizer *tok_ptr = tok_.get();
  DecodeFn decode = [tok_ptr](const std::vector<int32_t> &ids) {
    return tok_ptr->decode(ids, /*skip_special_tokens=*/true);
  };
  DecodeFn decode_keep_special = [tok_ptr](const std::vector<int32_t> &ids) {
    return tok_ptr->decode(ids, /*skip_special_tokens=*/false);
  };

  // Every size comes from the executor. max_blocks_per_seq is the longest
  // sequence the executor serves, in blocks.
  ServeConfig sc;
  sc.num_blocks = limits_.num_blocks;
  sc.block_size = limits_.block_size;
  sc.max_num_seqs = limits_.max_rows;
  sc.max_num_tokens = limits_.max_tokens_per_step;
  sc.max_blocks_per_seq = (limits_.max_seq_len + limits_.block_size - 1) / limits_.block_size;
  sc.vocab_size = tok_len;                 // len(tokenizer): the token mask's width
  sc.logits_width = limits_.vocab_size;    // the LM head's width
  // A recurrent layer's state is not saved at block edges yet, so a hit cannot skip its tokens.
  sc.enable_caching = cfg_.enable_caching && limits_.prefix_caching;
  std::fprintf(stderr,
               "[qix-engine] executor limits: %d blocks x %d tokens, %d rows, %d tokens per "
               "step, %d tokens per sequence (%d blocks), logits %d, tokenizer %d, weights "
               "%.2f GiB, KV pool %.2f GiB\n",
               sc.num_blocks, sc.block_size, sc.max_num_seqs, sc.max_num_tokens,
               limits_.max_seq_len, sc.max_blocks_per_seq, limits_.vocab_size, tok_len,
               limits_.weight_bytes / 1073741824.0, limits_.kv_pool_bytes / 1073741824.0);

  reported_id_ = cfg_.model_id.empty() ? model_name(cfg_.model_dir) : cfg_.model_id;
  metrics_page_ = std::make_unique<EngineMetricsPage>(reported_id_);

  // The synchronous forward: launch on slot 0, then collect it. Speculation is
  // off (num_spec_tokens 0), so the ragged outputs stay unused.
  Executor *ex = exec_.get();
  RequestFeed *feed = feed_.get();
  // Every step goes through here. A throw is a forward failure: it is kept for
  // /tnd/engine_info and passed on to the serve loop.
  const auto launch = [this, ex, feed](const tnd::BatchAssembler::AssembledBatch &batch,
                                       const ServerSamplingParams &step, const RowSampling *rows,
                                       int32_t slot) {
    feed->note_batch(batch);
    try {
      ex->launch(batch, step, rows, slot);
    } catch (const std::exception &e) {
      set_last_error("The model step failed: " + public_sentence(e.what(), cfg_.model_dir));
      throw;
    }
  };
  const auto collect = [this, ex](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) {
    try {
      return ex->collect(slot, rid, tok, fin);
    } catch (const std::exception &e) {
      set_last_error("The model step failed: " + public_sentence(e.what(), cfg_.model_dir));
      throw;
    }
  };
  ForwardSampleFn sync_forward =
      [launch, collect](const tnd::BatchAssembler::AssembledBatch &batch, const ServerSamplingParams &step,
           const std::vector<std::vector<int32_t>> *, const RowSampling *rows,
           uint64_t *out_req_ids, int32_t *out_tokens, bool *out_finished, int32_t *,
           int32_t *, int32_t *) -> int32_t {
    launch(batch, step, rows, 0);
    return collect(0, out_req_ids, out_tokens, out_finished);
  };
  loop_ = std::make_unique<ServeLoop>(sc, std::move(sync_forward), std::move(decode),
                                      metrics_page_.get());
  // A model with a recurrent layer keeps a state per request in the slot the loop hands out.
  loop_->set_request_slots(limits_.request_slots);
  loop_->set_keep_special_decode(std::move(decode_keep_special));
  if (tok_ptr->supports_decode_stream()) {
    loop_->set_decode_stream_factory([tok_ptr](bool skip_special) {
      DecodeStreamFns fns;
      std::shared_ptr<tnd::tokenize::DecodeStream> s(tok_ptr->new_decode_stream(skip_special));
      if (!s) return fns;
      fns.step = [tok_ptr, s](int32_t id, std::string *out) {
        return tok_ptr->decode_stream_step(*s, id, out);
      };
      fns.flush = [tok_ptr, s](std::string *out) { return tok_ptr->decode_stream_flush(*s, out); };
      return fns;
    });
  }
  if (cfg_.async_loop) {
    AsyncForwardFns fns;
    fns.launch = launch;
    fns.collect = collect;
    const bool on = loop_->set_async_forward(std::move(fns));
    std::fprintf(stderr, "[qix-engine] serve loop: %s\n",
                 on ? "async (launch step k+1 before collecting step k)" : "synchronous");
  } else {
    std::fprintf(stderr, "[qix-engine] serve loop: synchronous\n");
  }

  http_ = std::make_unique<HttpServer>(*loop_, *tmpl_, *tok_, reported_id_, cfg_.host, cfg_.port,
                                       metrics_page_.get(), sampling_defaults_);
  {
    tnd::server::RequestLimits rl;
    rl.header_bytes = 32 * 1024;  // four 8 KiB lines, the longest line the HTTP library takes
    // UNMEASURED: about 4 text bytes a token, up to 6 JSON bytes each, rounded up.
    rl.body_bytes = std::max<uint64_t>(1u << 20, 32ull * static_cast<uint64_t>(limits_.max_seq_len));
    rl.arrival_time = std::chrono::seconds(10);  // UNMEASURED: a local client sends a request in milliseconds
    http_->set_request_limits(rl);
  }
  try {
    http_->set_browser_guard(is_loopback(cfg_.host), cfg_.allowed_origins);
  } catch (const std::invalid_argument &e) {
    throw OriginError(e.what());
  }
  if (!cfg_.api_key.empty()) {
    const std::string kwhy = http_->set_api_key(cfg_.api_key);
    if (!kwhy.empty()) throw std::invalid_argument("the API key " + kwhy);
  }

  // Structured output, as py_module.cpp builds it; a failure leaves it off and
  // the server up (a request with a grammar is then answered 400).
  if (!loop_->grammar_refusal().empty()) {
    std::fprintf(stderr, "[qix-engine] structured output OFF: %s\n",
                 loop_->grammar_refusal().c_str());
  } else {
    try {
      auto compiler = GrammarCompilerService::from_tokenizer_json(
          cfg_.model_dir + "/tokenizer.json", tok_len, tok_->stop_token_ids(),
          GrammarCompilerOptions::derive(std::thread::hardware_concurrency())
              .within_http_workers(http_worker_threads(), kHttpControlWorkers)
              .with_environment());
      void *quota_ctx = nullptr;
      const auto *quota = static_cast<const tnd_admission_v1 *>(
          tnd_ph_admission(TND_ADMIT_STAGE_QUOTA, &quota_ctx));
      install_work_budget(*compiler, quota, quota_ctx);
      grammar_compiler_ = std::move(compiler);
      http_->set_grammar_compiler(grammar_compiler_.get());
      std::fprintf(stderr, "[qix-engine] structured output ON: %s\n",
                   grammar_compiler_->describe().c_str());
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[qix-engine] structured output OFF: %s\n", e.what());
    }
  }

  // A forward failure closes acceptance in the loop; the listener is ours to
  // stop. It runs on the driver thread, which stop() joins before any member is
  // destroyed, so `this` is live whenever it fires.
  loop_->set_fatal_handler([this] {
    events_->close();
    if (http_) http_->stop();
  });
}

NativeServer::~NativeServer() { stop(); }

void NativeServer::set_on_listener_exit(std::function<void()> fn) {
  on_listener_exit_ = std::move(fn);
}

void NativeServer::start() {
  using tnd::server::DesktopRoutes;
  std::lock_guard<std::mutex> g(life_mu_);
  if (started_) throw std::logic_error("NativeServer::start called twice");
  if (stopped_) throw std::logic_error("NativeServer::start after stop");
  loop_->check_seq_capacity();
  // The event queues are taken before the listener sizes them and before the
  // loop reads its subscription.
  DesktopRoutes routes;
  routes.engine_info = [this] { return engine_info(); };
  routes.kv_map = [this] { return kv_map(); };
  if (feed_->attach())
    routes.events = events_.get();
  else
    std::fprintf(stderr, "[qix-engine] /tnd/events OFF: an EVENTS provider is already attached\n");
  http_->set_desktop_routes(std::move(routes));
  if (http_->prepare_and_bind() < 0) {
    feed_->detach();
    throw std::runtime_error(http_->bind_error());
  }
  // Publish the capacity first, then readiness: a reader that sees ready must
  // see a nonzero pool.
  metrics_page_->publish_capacity(static_cast<uint64_t>(loop_->num_total_blocks()),
                                  static_cast<uint64_t>(loop_->num_free_blocks()));
  metrics_page_->set_workload_ready(true);
  feed_->start();
  loop_->start();
  started_ = true;
  std::fprintf(stderr,
               "[qix-engine] shutdown drain: on SIGTERM the engine finishes in-flight requests "
               "for up to %.1f s (tnd::stop::kDrainGraceCapMs)\n",
               tnd::stop::kDrainGraceCapMs / 1000.0);
  http_thread_ = std::thread([this] {
    try {
      http_->listen_after_bind();
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[qix-engine] HTTP listener failed: %s\n", e.what());
    }
    if (!stop_called_.load(std::memory_order_acquire))
      failed_.store(true, std::memory_order_release);
    if (on_listener_exit_) on_listener_exit_();
  });
}

int NativeServer::port() const { return http_ ? http_->bound_port() : -1; }

DrainResult NativeServer::drain() {
  DrainResult r;
  {
    std::lock_guard<std::mutex> g(life_mu_);
    if (!started_ || stopped_) return r;
  }
  if (!http_->begin_drain()) {
    r.left = http_->in_flight();
    return r;
  }
  r.began = true;
  const auto t0 = std::chrono::steady_clock::now();
  r.drained = http_->wait_drained(std::chrono::milliseconds(tnd::stop::kDrainGraceCapMs));
  r.waited_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.left = http_->in_flight();
  return r;
}

void NativeServer::stop() {
  std::lock_guard<std::mutex> g(life_mu_);
  if (stopped_) return;
  stopped_ = true;
  stop_called_.store(true, std::memory_order_release);
  // The last events go out, then every event stream ends: none holds the stop back.
  feed_->stop();
  events_->close();
  if (http_) http_->stop();
  if (http_thread_.joinable()) http_thread_.join();
  if (loop_) loop_->stop();
  feed_->detach();  // the driver and the HTTP workers are joined
}

void NativeServer::set_last_error(std::string sentence) {
  std::lock_guard<std::mutex> g(error_mu_);
  last_error_ = std::move(sentence);
}

nlohmann::ordered_json NativeServer::engine_info() const {
  using Json = nlohmann::ordered_json;
  const auto known = [](uint64_t v) { return v > 0 ? Json(v) : Json(nullptr); };
  Json quantization(nullptr);
  if (facts_.quant_bits > 0)
    quantization = Json{{"bits", facts_.quant_bits}, {"group_size", facts_.quant_group_size}};
  std::string error;
  {
    std::lock_guard<std::mutex> g(error_mu_);
    error = last_error_;
  }
  Json j;
  j["version"] = nullptr;  // this build passes no version to the compiler
  j["model"] = reported_id_;
  j["gpu"] = facts_.gpu.empty() ? Json(nullptr) : Json(facts_.gpu);
  // The longest sequence this engine serves: the model's context, or less when memory is short.
  j["context_length"] = known(static_cast<uint64_t>(limits_.max_seq_len));
  j["quantization"] = std::move(quantization);
  j["block_tokens"] = limits_.block_size;
  j["model_bytes"] = known(limits_.weight_bytes);
  j["kv_bytes"] = known(limits_.kv_pool_bytes);
  j["budget_bytes"] = known(facts_.budget_bytes);
  j["footprint_bytes"] = known(physical_footprint());
  j["last_error"] = error.empty() ? Json(nullptr) : Json(error);
  return j;
}

tnd::server::KvMap NativeServer::kv_map() const {
  std::vector<uint8_t> states;
  states.reserve(static_cast<size_t>(limits_.num_blocks));
  loop_->block_states(&states);  // the only part under the engine's lock
  tnd::server::KvMap m;
  m.total = static_cast<int64_t>(states.size());
  m.block_tokens = limits_.block_size;
  for (const uint8_t s : states) {
    const auto state = static_cast<BlockState>(s);
    if (!m.runs.empty() && m.runs.back().first == state)
      ++m.runs.back().second;
    else
      m.runs.emplace_back(state, 1);
  }
  return m;
}

}  // namespace engine
}  // namespace tnd
