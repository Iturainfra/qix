// HttpServer's desktop routes and browser guard (csrc/server/desktop_routes.h),
// over real HTTP on an ephemeral port. The sources are fixed values; no request
// reaches the engine, so the forward is never called.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/server/chat_template.h"
#include "csrc/server/desktop_routes.h"
#include "csrc/server/http_server.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/tnd_httplib.h"
#include "csrc/tokenize/tokenizer.h"
#include "tests/raw_http.h"

using nlohmann::json;
using tnd::server::BlockState;
using tnd::server::DesktopRoutes;
using tnd::server::HttpServer;
using tnd::server::KvMap;
using tnd::server::RequestEvent;
using tnd::server::RequestEventRing;
using tnd::server::RequestPhase;
using namespace std::chrono_literals;

namespace {

const std::string kKey = "desktop-test-key";

tnd::server::ServeConfig small_loop() {
  tnd::server::ServeConfig c;
  c.num_blocks = 64;
  c.max_num_seqs = 4;
  c.vocab_size = 30522;  // tests/fixtures/tokenizer/tokenizer.json
  return c;
}

// The server and what it borrows. `configure` runs before the bind.
struct Served {
  std::unique_ptr<tnd::tokenize::Tokenizer> tok =
      tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  std::string why;
  tnd::server::ChatTemplate tmpl = tnd::server::chat_template_for(*tok, &why);
  tnd::server::ServeLoop loop{
      small_loop(), [](auto &&...) -> int32_t { return 0; },
      [](const std::vector<int32_t> &) { return std::string(); }};
  HttpServer server{loop, tmpl, *tok, "test-model", "127.0.0.1", 0};
  std::future<void> listener;
  int port = -1;

  template <class Configure>
  void start(Configure configure) {
    ASSERT_EQ(server.set_api_key(kKey), "");
    configure(server);
    port = server.prepare_and_bind();
    ASSERT_GT(port, 0) << server.bind_error();
    listener = std::async(std::launch::async, [this] { server.listen_after_bind(); });
    // stop() reaches only a listener that runs: wait for one answer.
    httplib::Client c("127.0.0.1", port);
    ASSERT_TRUE(c.Get("/health"));
  }
  ~Served() {
    server.stop();
    if (listener.valid()) listener.wait();
  }
};

// One open /tnd/events request, read on its own thread until the server ends it.
struct Stream {
  std::mutex mu;
  std::string text;
  std::atomic<int> status{0};
  std::future<bool> done;  // true: the server ended the response cleanly

  Stream(int port, const std::string &path) {
    done = std::async(std::launch::async, [this, port, path] {
      httplib::Client c("127.0.0.1", port);
      c.set_read_timeout(5, 0);
      auto r = c.Get(
          path, {{"Authorization", "Bearer " + kKey}},
          [this](const httplib::Response &res) {
            status = res.status;
            return true;
          },
          [this](const char *d, size_t n) {
            std::lock_guard<std::mutex> g(mu);
            text.append(d, n);
            return true;
          });
      return static_cast<bool>(r);
    });
  }
  std::string read() {
    std::lock_guard<std::mutex> g(mu);
    return text;
  }
  bool saw(const std::string &what) {
    for (int i = 0; i < 500; ++i) {
      if (read().find(what) != std::string::npos) return true;
      std::this_thread::sleep_for(10ms);
    }
    return false;
  }
  bool ended(std::chrono::milliseconds cap) {
    return done.wait_for(cap) == std::future_status::ready;
  }
};

std::string get(const std::string &path, const std::string &headers) {
  return "GET " + path + " HTTP/1.1\r\n" + headers + "Authorization: Bearer " + kKey +
         "\r\n\r\n";
}

// A connected loopback socket, or -1.
int connect_to(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) return -1;
  return fd;
}

// Sends `head`, then `later` in a second write, and returns every byte up to
// the server's close. The pause keeps `later` out of the server's first read.
std::string all_answers(int port, const std::string &head, const std::string &later) {
  const int fd = connect_to(port);
  if (fd < 0) return "";
  (void)::send(fd, head.data(), head.size(), 0);
  std::this_thread::sleep_for(200ms);
  // The server may have closed already; that send must not raise SIGPIPE,
  // which httplib::Server ignores in this process.
  (void)::send(fd, later.data(), later.size(), 0);
  std::string out;
  for (;;) {
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, 2000) <= 0) break;
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) break;
    out.append(tmp, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

}  // namespace

TEST(DesktopRoutes, BrowserGuardRefusesRebindingAndForeignOrigins) {
  Served s;
  s.start([](HttpServer &h) {
    for (const char *bad : {"*", "", "null", "a.example", "http://a.example/",
                            "http://a.example/x", "http://*.a.example", "http://a.example:"})
      EXPECT_THROW(h.set_browser_guard(true, {bad}), std::invalid_argument) << bad;
    h.set_browser_guard(true, {"tauri://localhost", "http://[::1]:1420"});
  });
  const std::string port = std::to_string(s.port);
  const std::string host = "Host: 127.0.0.1:" + port + "\r\n";
  auto status = [&](const std::string &request) {
    const auto r = tnd_test::raw_http(s.port, request, 3000);
    EXPECT_TRUE(r.complete) << request;
    EXPECT_EQ(r.head.find("Access-Control"), std::string::npos) << r.head;
    EXPECT_EQ(r.body.find("evil"), std::string::npos) << "a refusal never echoes a header";
    return r.status;
  };

  for (const std::string &ok : {host, "Host: localhost:" + port + "\r\n",
                                "Host: LocalHost:" + port + "\r\n", "Host: [::1]:" + port + "\r\n"})
    EXPECT_EQ(status(get("/v1/models", ok)), 200) << ok;
  for (const std::string &bad :
       {"Host: evil.example:" + port + "\r\n", "Host: 127.0.0.1.evil.example:" + port + "\r\n",
        std::string("Host: 127.0.0.1\r\n"), "Host: 127.0.0.1:" + port + "0\r\n", std::string(),
        host + host}) {
    for (const char *path : {"/v1/models", "/health", "/no/such/path"})
      EXPECT_EQ(status(get(path, bad)), 403) << path << " " << bad;
  }
  // The guard answers before the key check.
  EXPECT_EQ(status("GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n"), 403);

  EXPECT_EQ(status(get("/v1/models", host + "Origin: TAURI://LocalHost\r\n")), 200);
  EXPECT_EQ(status(get("/v1/models", host + "Origin: http://[::1]:1420\r\n")), 200);
  for (const char *bad : {"Origin: http://evil.example\r\n", "Origin: null\r\n",
                          "Origin: tauri://localhost.evil.example\r\n", "Origin: \r\n",
                          "Origin: tauri://localhost\r\nOrigin: tauri://localhost\r\n"})
    EXPECT_EQ(status(get("/v1/models", host + bad)), 403) << bad;

  const std::string post = "POST /v1/chat/completions HTTP/1.1\r\n" + host +
                           "Authorization: Bearer " + kKey +
                           "\r\nOrigin: http://evil.example\r\nContent-Type: text/plain\r\n";
  EXPECT_EQ(status(post + "Content-Length: 2\r\n\r\n{}"), 403);
  // A body that is declared and never sent: answered at once, then closed.
  const auto big = tnd_test::raw_http(s.port, post + "Content-Length: 100000000\r\n\r\n", 3000,
                                      /*wait_close=*/true);
  EXPECT_EQ(big.status, 403);
  EXPECT_TRUE(big.closed);

  // cpp-httplib answers a too-long URI without routing it. The bytes it leaves
  // must not run as a second request that names a local Host.
  const std::string hidden = get("/v1/models", host);
  const std::string got = all_answers(
      s.port,
      "POST /" + std::string(9000, 'a') + " HTTP/1.1\r\nHost: evil.example\r\n" +
          "Content-Length: " + std::to_string(hidden.size()) + "\r\n\r\n",
      hidden);
  EXPECT_NE(got.find(" 414 "), std::string::npos) << got;
  EXPECT_EQ(got.find(" 200 "), std::string::npos) << got;
  EXPECT_EQ(got.find("test-model"), std::string::npos) << got;
}

TEST(DesktopRoutes, ServesTheSourcesBehindTheKeyAndStopEndsOpenStreams) {
  RequestEventRing ring(20000);
  std::atomic<int> reads{0};
  const nlohmann::ordered_json info = {{"model", "test-model"}, {"gpu", "test"}};
  auto kv = [&reads] {
    KvMap m;
    m.total = 9;
    m.block_tokens = 16;
    m.runs = {{BlockState::kUsed, 4}, {BlockState::kCached, 2}, {BlockState::kFree, ++reads}};
    return m;
  };
  RequestEvent e;
  e.id = 7;
  e.prompt_tokens = 10;
  e.cached_tokens = 4;
  ring.push(e);
  e.phase = RequestPhase::kDecode;
  ring.push(e);

  auto s = std::make_unique<Served>();
  s->start([&](HttpServer &h) { h.set_desktop_routes({[&info] { return info; }, kv, &ring}); });
  httplib::Client c("127.0.0.1", s->port);
  const httplib::Headers key = {{"Authorization", "Bearer " + kKey}};
  for (const char *path : {"/tnd/engine_info", "/tnd/kv_map", "/tnd/events"}) {
    auto r = c.Get(path);
    ASSERT_TRUE(r) << path;
    EXPECT_EQ(r->status, 401) << path;
  }
  auto r = c.Get("/tnd/engine_info", key);
  ASSERT_TRUE(r);
  EXPECT_EQ(r->body, info.dump());
  r = c.Get("/tnd/kv_map", key);
  ASSERT_TRUE(r);
  EXPECT_EQ(r->body,
            R"({"total":9,"block_tokens":16,"runs":[["used",4],["cached",2],["free",1]]})");
  auto again = c.Get("/tnd/kv_map", key);
  ASSERT_TRUE(again);
  EXPECT_EQ(again->body, r->body);
  EXPECT_EQ(reads.load(), 1) << "one read of the source per second";
  std::this_thread::sleep_for(1100ms);
  ASSERT_TRUE(c.Get("/tnd/kv_map", key));
  EXPECT_EQ(reads.load(), 2);

  for (const char *bad : {"x", "-1", "", "1.5", "99999999999999999999"}) {
    auto b = c.Get(std::string("/tnd/events?after=") + bad, key);
    ASSERT_TRUE(b) << bad;
    EXPECT_EQ(b->status, 400) << bad;
  }

  Stream all(s->port, "/tnd/events");
  ASSERT_TRUE(all.saw(R"("seq":2,)")) << all.read();
  EXPECT_NE(all.read().find("data: {\"seq\":1,\"id\":7,\"phase\":\"queued\""), std::string::npos)
      << all.read();
  Stream rest(s->port, "/tnd/events?after=2");
  ASSERT_TRUE(rest.saw(": keep-alive\n\n")) << rest.read();
  e.phase = RequestPhase::kDone;
  ring.push(e);
  EXPECT_TRUE(all.saw("\"phase\":\"done\"")) << all.read();
  ASSERT_TRUE(rest.saw("\"seq\":3,")) << rest.read();
  EXPECT_EQ(rest.read().find("\"seq\":2,"), std::string::npos) << rest.read();
  EXPECT_EQ(all.status.load(), 200);
  EXPECT_EQ(s->server.in_flight(), 0) << "a stream is not an inference request";

  // A client that stops reading: the worker blocks in a write once the socket
  // buffers fill, and stop() still has to get it back.
  for (int i = 0; i < 19000; ++i) ring.push(e);
  const int stalled = connect_to(s->port);
  ASSERT_GE(stalled, 0);
  const int small = 4096;
  ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, &small, sizeof(small));
  const std::string ask = get("/tnd/events", "Host: 127.0.0.1\r\n");
  ASSERT_EQ(::send(stalled, ask.data(), ask.size(), 0), static_cast<ssize_t>(ask.size()));

  // Four places: `all`, `rest`, `stalled`, one more. A fifth ends the oldest
  // and the control routes still answer.
  Stream fourth(s->port, "/tnd/events?after=999999");
  ASSERT_TRUE(fourth.saw(": keep-alive")) << fourth.read();
  std::this_thread::sleep_for(300ms);
  EXPECT_FALSE(all.ended(0ms));
  Stream fifth(s->port, "/tnd/events?after=999999");
  ASSERT_TRUE(fifth.saw(": keep-alive")) << fifth.read();
  EXPECT_EQ(fifth.status.load(), 200);
  EXPECT_TRUE(all.ended(2s)) << "the oldest stream made room";
  EXPECT_FALSE(rest.ended(300ms)) << "only the oldest";
  EXPECT_FALSE(fourth.ended(0ms));
  auto health = c.Get("/health");
  ASSERT_TRUE(health);
  EXPECT_EQ(health->status, 200);

  const auto t0 = std::chrono::steady_clock::now();
  s->server.stop();
  EXPECT_EQ(s->listener.wait_for(2s), std::future_status::ready) << "a stream held stop()";
  EXPECT_TRUE(rest.ended(2s));
  EXPECT_TRUE(fourth.ended(2s));
  EXPECT_TRUE(fifth.ended(2s));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 2s);
  ::close(stalled);
}

TEST(DesktopRoutes, StreamsEndOnDrainAndRingCloseAndNothingIsOnByDefault) {
  {
    Served plain;
    plain.start([](HttpServer &) {});
    for (const char *path : {"/tnd/engine_info", "/tnd/kv_map", "/tnd/events"}) {
      const auto r = tnd_test::raw_http(plain.port, get(path, "Host: evil.example\r\n"), 3000);
      EXPECT_EQ(r.status, 404) << path;
    }
    const auto r = tnd_test::raw_http(
        plain.port, get("/v1/models", "Host: evil.example\r\nOrigin: http://evil.example\r\n"),
        3000);
    EXPECT_EQ(r.status, 200) << "no guard was installed";
  }
  for (const bool drain : {true, false}) {
    RequestEventRing ring(8);
    ring.push(RequestEvent{});
    Served s;
    s.start([&](HttpServer &h) {
      h.set_desktop_routes({nullptr, nullptr, &ring});
      EXPECT_EQ(h.in_flight(), 0);
    });
    s.loop.start();
    httplib::Client c("127.0.0.1", s.port);
    auto r = c.Get("/tnd/kv_map", {{"Authorization", "Bearer " + kKey}});
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 404) << "a route with no source is not registered";
    Stream stream(s.port, "/tnd/events");
    ASSERT_TRUE(stream.saw("\"seq\":1,")) << stream.read();
    if (drain) {
      ASSERT_TRUE(s.server.begin_drain());
      EXPECT_TRUE(s.server.wait_drained(1s));
    } else {
      ring.close();
    }
    ASSERT_TRUE(stream.ended(2s)) << (drain ? "drain" : "close");
    EXPECT_TRUE(stream.done.get()) << "the response ends with its last chunk";
  }
}

TEST(DesktopRoutes, RequestLimitsEndOversizedAndSlowRequests) {
  Served s;
  s.start([](HttpServer &h) {
    h.set_request_limits({4096, 2048, 1s});
    EXPECT_NE(h.set_tls("cert.pem", "key.pem"), "") << "no limits under TLS";
  });
  EXPECT_THROW(s.server.set_request_limits({}), std::logic_error);
  const std::string auth = "Authorization: Bearer " + kKey + "\r\n";
  const std::string post = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + auth;
  const std::string chunked = post + "Transfer-Encoding: chunked\r\n\r\n";
  auto first_line = [&](const std::string &request) {
    const std::string got = all_answers(s.port, request, "");
    return got.substr(0, got.find("\r\n"));
  };

  // Within every limit: the handler reads the body and answers it.
  auto r = tnd_test::raw_http(s.port, post + "Content-Length: 2\r\n\r\n{}", 3000);
  EXPECT_EQ(r.status, 400) << r.head;
  EXPECT_NE(r.body.find("invalid_request_error"), std::string::npos) << r.body;
  // The key keeps its connection; a caller without it keeps none.
  r = tnd_test::raw_http(s.port, get("/v1/models", "Host: x\r\n"), 1000, true);
  EXPECT_EQ(r.status, 200);
  EXPECT_FALSE(r.closed) << r.head;
  r = tnd_test::raw_http(s.port, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n", 3000, true);
  EXPECT_EQ(r.status, 200);
  EXPECT_TRUE(r.closed) << "a stranger's idle connection holds a worker";

  // A declared body over the cap: refused with none of it sent.
  r = tnd_test::raw_http(s.port, post + "Content-Length: 2049\r\n\r\n", 3000, true);
  EXPECT_EQ(r.status, 413);
  EXPECT_TRUE(r.closed);
  // A chunked body is counted, and so is an endless chunk-size line.
  EXPECT_NE(first_line(chunked + "a00\r\n" + std::string(2560, 'x') + "\r\n0\r\n\r\n")
                .find(" 413 "),
            std::string::npos);
  EXPECT_NE(first_line(chunked + std::string(3000, '1')).find(" 413 "), std::string::npos);
  // A header line with no end, past the cap.
  EXPECT_NE(first_line("GET /health HTTP/1.1\r\nX: " + std::string(6000, 'a')).find(" 431 "),
            std::string::npos);

  // The same line sent one byte at a time: cut off at the arrival time, not
  // held for the read timeout.
  const auto t0 = std::chrono::steady_clock::now();
  const int fd = connect_to(s.port);
  ASSERT_GE(fd, 0);
  const std::string start = "GET /health HTTP/1.1\r\nX: ";
  (void)::send(fd, start.data(), start.size(), 0);
  bool closed = false;
  while (!closed && std::chrono::steady_clock::now() - t0 < 4s) {
    (void)::send(fd, "a", 1, 0);
    pollfd p{fd, POLLIN, 0};
    char tmp[512];
    if (::poll(&p, 1, 50) > 0) closed = ::recv(fd, tmp, sizeof tmp, 0) <= 0;
  }
  ::close(fd);
  EXPECT_TRUE(closed) << "a slow header line held its worker";
  EXPECT_GE(std::chrono::steady_clock::now() - t0, 900ms);

  // A connection that sends nothing, and a body that never comes.
  const auto t1 = std::chrono::steady_clock::now();
  EXPECT_EQ(all_answers(s.port, "", ""), "");
  EXPECT_LT(std::chrono::steady_clock::now() - t1, 1900ms);
  r = tnd_test::raw_http(s.port, post + "Content-Length: 100\r\n\r\n{", 4000, true);
  EXPECT_EQ(r.status, 400) << r.head;
  EXPECT_TRUE(r.closed);
}

TEST(DesktopRoutes, HealthTellsAStrangerOnlyItsStatusBehindTheGuard) {
  Served s;
  s.start([](HttpServer &h) { h.set_browser_guard(true, {}); });
  httplib::Client c("127.0.0.1", s.port);
  auto stranger = c.Get("/health");
  ASSERT_TRUE(stranger);
  EXPECT_EQ(stranger->status, 200);
  EXPECT_EQ(stranger->body, R"({"status":"ok"})");
  auto wrong = c.Get("/health", {{"Authorization", "Bearer not-the-key"}});
  ASSERT_TRUE(wrong);
  EXPECT_EQ(wrong->body, stranger->body);
  auto owner = c.Get("/health", {{"Authorization", "Bearer " + kKey}});
  ASSERT_TRUE(owner);
  const json full = json::parse(owner->body);
  EXPECT_EQ(full["model"], "test-model");
  EXPECT_TRUE(full.contains("waiting") && full.contains("conversations")) << owner->body;
}
