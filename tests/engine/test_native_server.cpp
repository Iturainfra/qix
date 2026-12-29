// NativeServer (csrc/engine/native_server.h) serves a real HTTP streaming chat
// request from a C++ executor, with no Python. The executor here is a test-only
// script: row i of request r gets the next word of a fixed reply, so the
// streamed text, the finish reason and the usage are known in advance. The last
// two tests read what a desktop app reads: request events, the KV block map,
// engine_info and the browser guard.

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/engine/executor.h"
#include "csrc/engine/native_server.h"
#include "csrc/server/tnd_httplib.h"

using nlohmann::json;
using tnd::engine::Executor;
using tnd::engine::ExecutorLimits;
using tnd::engine::NativeServer;
using tnd::engine::NativeServerConfig;

namespace {

const std::vector<std::string> kReply = {"hello", "world", "from", "the", "engine"};

// The reply's ids in the fixture's WordPiece vocabulary.
std::vector<int32_t> reply_ids() {
  std::ifstream f(std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json");
  std::stringstream ss;
  ss << f.rdbuf();
  const json vocab = json::parse(ss.str())["model"]["vocab"];
  std::vector<int32_t> ids;
  for (const auto &w : kReply) ids.push_back(vocab.at(w).get<int32_t>());
  return ids;
}

// Deterministic executor. launch() decides every row's token at once (so the
// async loop's row_token_in_flight rows need no device store) and keeps it in
// the slot until collect(). Invariant it checks: a slot is collected once per
// launch, and a launch never lands on a slot still in flight.
class ScriptExecutor : public Executor {
public:
  explicit ScriptExecutor(std::vector<int32_t> script) : script_(std::move(script)) {
    limits_.vocab_size = 30522;  // tests/fixtures/tokenizer/tokenizer.json
    limits_.block_size = 16;
    limits_.num_blocks = 256;
    limits_.max_rows = 4;
    limits_.max_tokens_per_step = 4096;
    limits_.max_seq_len = 1024;
  }
  const ExecutorLimits &limits() const override { return limits_; }
  void launch(const tnd::BatchAssembler::AssembledBatch &b, const tnd::server::ServerSamplingParams &,
              const tnd::server::RowSampling *, int32_t slot) override {
    Slot &s = slots_.at(static_cast<size_t>(slot));
    if (s.in_flight) throw std::logic_error("launch on a slot still in flight");
    s.in_flight = true;
    s.rid.assign(b.req_ids, b.req_ids + b.num_reqs);
    s.tok.clear();
    for (int i = 0; i < b.num_reqs; ++i) {
      size_t &k = emitted_[b.req_ids[i]];
      s.tok.push_back(script_[k < script_.size() ? k : script_.size() - 1]);
      ++k;
    }
  }
  int32_t collect(int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) override {
    Slot &s = slots_.at(static_cast<size_t>(slot));
    if (!s.in_flight) throw std::logic_error("collect of a slot with nothing in flight");
    s.in_flight = false;
    for (size_t i = 0; i < s.rid.size(); ++i) {
      rid[i] = s.rid[i];
      tok[i] = s.tok[i];
      fin[i] = false;
    }
    return static_cast<int32_t>(s.rid.size());
  }

private:
  struct Slot {
    bool in_flight = false;
    std::vector<uint64_t> rid;
    std::vector<int32_t> tok;
  };
  ExecutorLimits limits_;
  std::vector<int32_t> script_;
  std::vector<Slot> slots_ = std::vector<Slot>(2);
  std::map<uint64_t, size_t> emitted_;
};

struct Streamed {
  std::string content, finish_reason;
  json usage;
  bool done = false;
};

Streamed read_sse(const std::string &body) {
  Streamed s;
  size_t pos = 0;
  for (size_t e; (e = body.find("\n\n", pos)) != std::string::npos; pos = e + 2) {
    const std::string frame = body.substr(pos, e - pos);
    if (frame == "data: [DONE]") {
      s.done = true;
      continue;
    }
    const json j = json::parse(frame.substr(6));
    if (j.contains("usage") && j["usage"].is_object()) s.usage = j["usage"];
    if (!j.contains("choices") || j["choices"].empty()) continue;
    const json &c = j["choices"][0];
    if (c.contains("delta") && c["delta"].contains("content") && c["delta"]["content"].is_string())
      s.content += c["delta"]["content"].get<std::string>();
    if (c.contains("finish_reason") && c["finish_reason"].is_string())
      s.finish_reason = c["finish_reason"].get<std::string>();
  }
  return s;
}

const char kChat[] =
    R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":5,"stream":true,)"
    R"("stream_options":{"include_usage":true}})";

void expect_scripted_stream(const httplib::Result &r) {
  ASSERT_TRUE(r);
  ASSERT_EQ(r->status, 200) << r->body;
  const Streamed s = read_sse(r->body);
  EXPECT_TRUE(s.done) << r->body;
  EXPECT_EQ(s.content, "hello world from the engine") << r->body;
  EXPECT_EQ(s.finish_reason, "length");
  ASSERT_TRUE(s.usage.is_object()) << r->body;
  EXPECT_EQ(s.usage["completion_tokens"].get<int>(), 5);
  EXPECT_GT(s.usage["prompt_tokens"].get<int>(), 0);
  EXPECT_EQ(s.usage["total_tokens"].get<int>(),
            s.usage["prompt_tokens"].get<int>() + s.usage["completion_tokens"].get<int>());
}

}  // namespace

// The async loop (the default), with an API key: /health is open, a wrong key
// gets 401, the right key gets the scripted stream with its usage.
TEST(NativeServer, StreamsChatOverHttpWithTheKey) {
  NativeServerConfig cfg;
  cfg.model_dir = TND_TEST_TOKENIZER_DIR;
  cfg.model_id = "test-model";
  cfg.api_key = "native-test-key";
  NativeServer server(cfg, std::make_unique<ScriptExecutor>(reply_ids()));
  server.start();
  ASSERT_GT(server.port(), 0);

  httplib::Client c("127.0.0.1", server.port());
  c.set_read_timeout(20, 0);
  auto health = c.Get("/health");
  ASSERT_TRUE(health);
  EXPECT_EQ(health->status, 200);

  auto wrong = c.Post("/v1/chat/completions", {{"Authorization", "Bearer wrong-key"}}, kChat,
                      "application/json");
  ASSERT_TRUE(wrong);
  EXPECT_EQ(wrong->status, 401);
  auto none = c.Post("/v1/chat/completions", kChat, "application/json");
  ASSERT_TRUE(none);
  EXPECT_EQ(none->status, 401);

  expect_scripted_stream(c.Post("/v1/chat/completions",
                                {{"Authorization", "Bearer native-test-key"}}, kChat,
                                "application/json"));
  const tnd::engine::DrainResult d = server.drain();
  EXPECT_TRUE(d.began);
  EXPECT_TRUE(d.drained);
  server.stop();
  EXPECT_FALSE(server.failed());
}

// The synchronous loop serves the same stream; limits that cannot size a loop
// are refused before anything binds.
TEST(NativeServer, SynchronousLoopAndRefusedLimits) {
  NativeServerConfig cfg;
  cfg.model_dir = TND_TEST_TOKENIZER_DIR;
  cfg.async_loop = false;
  NativeServer server(cfg, std::make_unique<ScriptExecutor>(reply_ids()));
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  c.set_read_timeout(20, 0);
  expect_scripted_stream(c.Post("/v1/chat/completions", kChat, "application/json"));
  server.stop();

  class NoBlocks : public ScriptExecutor {
  public:
    NoBlocks() : ScriptExecutor(reply_ids()) { l_ = ScriptExecutor::limits(); l_.num_blocks = 0; }
    const ExecutorLimits &limits() const override { return l_; }
    ExecutorLimits l_;
  };
  EXPECT_THROW(NativeServer(cfg, std::make_unique<NoBlocks>()), std::invalid_argument);
  EXPECT_THROW(NativeServer(cfg, nullptr), std::invalid_argument);

  // A head narrower than the tokenizer, and a listener other machines reach with no key, are refused.
  class NarrowHead : public NoBlocks {
  public:
    NarrowHead() { l_.num_blocks = ScriptExecutor::limits().num_blocks; l_.vocab_size = 1000; }
  };
  EXPECT_THROW(NativeServer(cfg, std::make_unique<NarrowHead>()), std::invalid_argument);
  NativeServerConfig open = cfg;
  open.host = "0.0.0.0";
  EXPECT_THROW(NativeServer(open, std::make_unique<ScriptExecutor>(reply_ids())), std::invalid_argument);
  for (const char *host : {"127.0.0.1", "127.1.2.3", "::1", "[::1]", "localhost"}) EXPECT_TRUE(tnd::engine::is_loopback(host)) << host;
  for (const char *host : {"127.example.com", "0.0.0.0", "10.0.0.1", "::", "128.0.0.1"})
    EXPECT_FALSE(tnd::engine::is_loopback(host)) << host;
}

namespace {

// collect() waits while the gate is shut, so a test can look at a request that is running.
class GatedExecutor : public ScriptExecutor {
public:
  GatedExecutor() : ScriptExecutor(reply_ids()) {}
  int32_t collect(int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) override {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] { return open_; });
    }
    return ScriptExecutor::collect(slot, rid, tok, fin);
  }
  void set_open(bool open) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      open_ = open;
    }
    cv_.notify_all();
  }

private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool open_ = true;
};

// Blocks in each state, after checking that the runs add up to the pool.
std::map<std::string, int64_t> read_kv_map(int port) {
  httplib::Client c("127.0.0.1", port);
  auto r = c.Get("/tnd/kv_map");
  std::map<std::string, int64_t> n;
  EXPECT_TRUE(r && r->status == 200);
  if (!r || r->status != 200) return n;
  const json m = json::parse(r->body);
  int64_t sum = 0;
  for (const json &run : m["runs"]) {
    n[run[0].get<std::string>()] += run[1].get<int64_t>();
    sum += run[1].get<int64_t>();
  }
  EXPECT_EQ(sum, m["total"].get<int64_t>()) << r->body;
  EXPECT_EQ(m["total"].get<int64_t>(), 256);
  EXPECT_EQ(m["block_tokens"].get<int>(), 16);
  return n;
}

}  // namespace

// Two streamed chats with the same long prompt. Each sends prefill, decode and
// done in that order; the second takes blocks from the prefix cache. The block
// map adds up to the pool, with held blocks while a request runs and cached
// ones after it.
TEST(NativeServer, ReportsEachRequestsEventsAndTheBlockMap) {
  NativeServerConfig cfg;
  cfg.model_dir = TND_TEST_TOKENIZER_DIR;
  auto exec = std::make_unique<GatedExecutor>();
  GatedExecutor *gate = exec.get();
  NativeServer server(cfg, std::move(exec));
  server.start();

  std::string words;
  for (int i = 0; i < 20; ++i) words += "hello world from the engine ";
  const std::string chat = json{{"messages", {{{"role", "user"}, {"content", words}}}},
                                {"max_tokens", 5},
                                {"stream", true},
                                {"stream_options", {{"include_usage", true}}}}
                               .dump();
  const auto ask = [&] {
    httplib::Client c("127.0.0.1", server.port());
    c.set_read_timeout(20, 0);
    expect_scripted_stream(c.Post("/v1/chat/completions", chat, "application/json"));
  };
  ask();

  gate->set_open(false);
  std::thread second;
  std::vector<json> events;
  std::map<std::string, int64_t> running;
  std::string buffer;
  httplib::Client reader("127.0.0.1", server.port());
  reader.set_read_timeout(20, 0);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  reader.Get("/tnd/events", [&](const char *data, size_t len) {
    buffer.append(data, len);
    for (size_t e; (e = buffer.find("\n\n")) != std::string::npos; buffer.erase(0, e + 2))
      if (buffer.rfind("data: ", 0) == 0) events.push_back(json::parse(buffer.substr(6, e - 6)));
    if (events.size() >= 3 && !second.joinable()) second = std::thread(ask);
    if (events.size() == 4 && running.empty()) {  // the second request is held in its first step
      running = read_kv_map(server.port());
      gate->set_open(true);
    }
    return events.size() < 6 && std::chrono::steady_clock::now() < deadline;
  });
  gate->set_open(true);
  if (second.joinable()) second.join();

  ASSERT_EQ(events.size(), 6u);
  const char *phases[] = {"prefill", "decode", "done"};
  for (size_t i = 0; i < events.size(); ++i) {
    EXPECT_EQ(events[i]["phase"], phases[i % 3]) << events[i].dump();
    EXPECT_EQ(events[i]["id"], events[i - i % 3]["id"]);
    if (i > 0) {
      EXPECT_GT(events[i]["seq"].get<uint64_t>(), events[i - 1]["seq"].get<uint64_t>());
      EXPECT_GE(events[i]["t"].get<double>(), events[i - 1]["t"].get<double>()) << events[i].dump();
    }
  }
  EXPECT_NE(events[0]["id"], events[3]["id"]);
  EXPECT_EQ(events[0]["cached"].get<int>(), 0);
  EXPECT_FALSE(events[0].contains("prompt")) << events[0].dump();
  const json &done = events[5];
  EXPECT_EQ(done["output"].get<int>(), 5);
  EXPECT_GT(done["cached"].get<int>(), 0);
  EXPECT_EQ(done["cached"], events[3]["cached"]);
  EXPECT_GT(done["prompt"].get<int>(), done["cached"].get<int>());
  EXPECT_EQ(done["fresh"].get<int>(), done["prompt"].get<int>() - done["cached"].get<int>());
  EXPECT_GT(running["used"], 0);

  // The server answers from the last read of the map for one second.
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  std::map<std::string, int64_t> after = read_kv_map(server.port());
  EXPECT_EQ(after["used"], 0);
  EXPECT_GT(after["cached"], 0);
  server.stop();
  EXPECT_FALSE(server.failed());
}

// engine_info with no model id names no folder, an unknown value is null, and
// the browser guard is on with no flag set.
TEST(NativeServer, EngineInfoNamesNoPathAndTheGuardIsOn) {
  NativeServerConfig cfg;
  cfg.model_dir = TND_TEST_TOKENIZER_DIR;
  cfg.allowed_origins = {"http://app.example"};
  NativeServer server(cfg, std::make_unique<ScriptExecutor>(reply_ids()));
  server.start();
  httplib::Client c("127.0.0.1", server.port());

  auto r = c.Get("/tnd/engine_info");
  ASSERT_TRUE(r);
  ASSERT_EQ(r->status, 200) << r->body;
  const json info = json::parse(r->body);
  EXPECT_EQ(info["model"], "tokenizer");
  EXPECT_EQ(info["context_length"].get<int>(), 1024);
  EXPECT_EQ(info["block_tokens"].get<int>(), 16);
  EXPECT_GT(info["footprint_bytes"].get<uint64_t>(), 0u);
  for (const char *unknown : {"version", "gpu", "quantization", "model_bytes", "kv_bytes",
                              "budget_bytes", "last_error"}) {
    ASSERT_TRUE(info.contains(unknown)) << unknown;
    EXPECT_TRUE(info[unknown].is_null()) << unknown;
  }
  auto models = c.Get("/v1/models");
  ASSERT_TRUE(models);
  EXPECT_EQ(models->body.find(TND_TEST_TOKENIZER_DIR), std::string::npos) << models->body;

  const std::string port = std::to_string(server.port());
  const auto status = [&](const httplib::Headers &h) {
    auto got = c.Get("/tnd/engine_info", h);
    return got ? got->status : 0;
  };
  EXPECT_EQ(status({{"Host", "evil.example:" + port}}), 403);
  EXPECT_EQ(status({{"Origin", "http://evil.example"}}), 403);
  EXPECT_EQ(status({{"Origin", "http://app.example"}}), 200);
  server.stop();

  cfg.allowed_origins = {"*"};
  EXPECT_THROW(NativeServer(cfg, std::make_unique<ScriptExecutor>(reply_ids())),
               tnd::engine::OriginError);
  EXPECT_EQ(tnd::engine::public_sentence("cannot read /Users/a b/m/config.json\nmore", "/Users/a b/m"),
            "cannot read m/config.json");
  EXPECT_EQ(tnd::engine::public_sentence("/Users/a/.cache/x/y.json: bad", "/tmp/m"), "y.json: bad");
}
