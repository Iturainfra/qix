// KV event publisher: the configuration, the exact msgpack bytes, the ZMTP
// frames, and one subscriber over a real TCP socket.
#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/server/kv_events.h"
#include "server_kv_events_test_client.h"

namespace tnd {
namespace server {
namespace {

using json = nlohmann::json;

KvEventItem stored(uint64_t hash, bool has_parent, uint64_t parent, std::vector<int32_t> tokens) {
  KvEventItem it;
  it.rec.kind = KvEventKind::kStored;
  it.rec.hash = hash;
  it.rec.has_parent = has_parent ? 1 : 0;
  it.rec.parent = parent;
  it.tokens = std::move(tokens);
  return it;
}
KvEventItem removed(uint64_t hash) {
  KvEventItem it;
  it.rec.kind = KvEventKind::kRemoved;
  it.rec.hash = hash;
  return it;
}
KvEventItem cleared() {
  KvEventItem it;
  it.rec.kind = KvEventKind::kCleared;
  return it;
}

std::string hex(const std::string &s) {
  static const char *d = "0123456789abcdef";
  std::string o;
  for (unsigned char c : s) {
    o += d[c >> 4];
    o += d[c & 15];
  }
  return o;
}

TEST(KvEventsConfig, EmptyTextIsOffAndVllmsKeysParse) {
  EXPECT_FALSE(parse_kv_events_config("").enabled);
  EXPECT_FALSE(parse_kv_events_config("{}").enabled);
  const KvEventsConfig c = parse_kv_events_config(
      R"({"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:6001","topic":"kv@p@m",
          "hwm":7,"buffer_steps":10,"max_queue_size":5})");
  EXPECT_TRUE(c.enabled);
  EXPECT_EQ(c.host, "0.0.0.0");
  EXPECT_EQ(c.port, 6001);
  EXPECT_EQ(c.topic, "kv@p@m");
  EXPECT_EQ(c.hwm, 7);
  // Loopback unless the endpoint says otherwise; vLLM's default port.
  const KvEventsConfig d = parse_kv_events_config(R"({"enable_kv_cache_events":true})");
  EXPECT_EQ(d.host, "127.0.0.1");
  EXPECT_EQ(d.port, 5557);
  EXPECT_FALSE(parse_kv_events_config(R"({"enable_kv_cache_events":true,"publisher":"null"})").enabled);
}

// tnd-serve gives every copy the same config, so copy N takes port + N.
TEST(KvEventsConfig, ACopyGetsItsOwnPort) {
  tnd::server::KvEventsConfig c;
  c.port = 5557;
  tnd::server::offset_kv_events_endpoint(c, 0);
  EXPECT_EQ(c.port, 5557);
  EXPECT_EQ(c.data_parallel_rank, 0);
  tnd::server::offset_kv_events_endpoint(c, 3);
  EXPECT_EQ(c.port, 5560);
  EXPECT_EQ(c.data_parallel_rank, 3);
  tnd::server::KvEventsConfig any;
  any.port = 0; // any free port stays any free port
  tnd::server::offset_kv_events_endpoint(any, 2);
  EXPECT_EQ(any.port, 0);
  tnd::server::KvEventsConfig high;
  high.port = 65535;
  EXPECT_THROW(tnd::server::offset_kv_events_endpoint(high, 1), std::invalid_argument);
  EXPECT_THROW(tnd::server::offset_kv_events_endpoint(high, -1), std::invalid_argument);
}

TEST(KvEventsConfig, RefusesWhatItCannotDo) {
  for (const char *bad : {
           "[1]", "not json", R"({"enable_kv_cache_events":"yes"})", R"({"publisher":"kafka"})",
           R"({"endpoint":"ipc:///tmp/x"})", R"({"endpoint":"tcp://host.example:5557"})",
           R"({"endpoint":"tcp://127.0.0.1"})", R"({"endpoint":"tcp://127.0.0.1:99999"})",
           R"({"replay_endpoint":"tcp://*:5558"})", R"({"hwm":0})", R"({"topic":5})"})
    EXPECT_THROW(parse_kv_events_config(bad), std::invalid_argument) << bad;
}

TEST(KvEventsRing, CapacityComesFromTheStepBound) {
  // 8,192 tokens of 16 per block is 512 blocks, plus one per row (64): 576 stored, as many removed,
  // one cleared, for each of 3 steps.
  EXPECT_EQ(kv_event_ring_capacity(8192, 16, 64, 3), (2u * 576u + 1u) * 3u);
  EXPECT_EQ(kv_event_ring_capacity(0, 0, 0, 0), 1u);
}

// The exact bytes of one batch: two chained stored records become one
// BlockStored, then one BlockRemoved, then AllBlocksCleared.
TEST(KvEventsEncode, BatchBytesAreExact) {
  const std::vector<KvEventItem> items = {
      stored(0x1122334455667788ull, false, 0, {1, 2}),
      stored(0xf0e0d0c0b0a09080ull, true, 0x1122334455667788ull, {300, 70000}),
      removed(5),
      cleared(),
  };
  const std::string got = encode_kv_event_batch(items, 2, 1766400000.5, 0);
  const std::string want =
      "93"                                   // [ts, events, rank]
      "cb41da524800200000"                   // 1766400000.5
      "93"                                   // three events
      "88"                                   // BlockStored: 8 keys
      "a474797065" "ab426c6f636b53746f726564"
      "ac626c6f636b5f686173686573" "92" "cf1122334455667788" "cff0e0d0c0b0a09080"
      "b1706172656e745f626c6f636b5f68617368" "c0"
      "a9746f6b656e5f696473" "94" "01" "02" "cd012c" "ce00011170"
      "aa626c6f636b5f73697a65" "02"
      "a76c6f72615f6964" "c0"
      "a66d656469756d" "a3475055"
      "a96c6f72615f6e616d65" "c0"
      "83"                                   // BlockRemoved: 3 keys
      "a474797065" "ac426c6f636b52656d6f766564"
      "ac626c6f636b5f686173686573" "91" "cf0000000000000005"
      "a66d656469756d" "a3475055"
      "81"                                   // AllBlocksCleared
      "a474797065" "b0416c6c426c6f636b73436c6561726564"
      "00";                                  // data_parallel_rank
  EXPECT_EQ(hex(got), want);

  // The same bytes read back by an independent msgpack decoder.
  const json j = json::from_msgpack(got);
  ASSERT_TRUE(j.is_array());
  ASSERT_EQ(j.size(), 3u);
  EXPECT_DOUBLE_EQ(j[0].get<double>(), 1766400000.5);
  EXPECT_EQ(j[1][0]["type"], "BlockStored");
  EXPECT_EQ(j[1][0]["block_hashes"], (json::array({0x1122334455667788ull, 0xf0e0d0c0b0a09080ull})));
  EXPECT_TRUE(j[1][0]["parent_block_hash"].is_null());
  EXPECT_EQ(j[1][0]["token_ids"], (json::array({1, 2, 300, 70000})));
  EXPECT_EQ(j[1][0]["block_size"], 2);
  EXPECT_EQ(j[1][0]["medium"], "GPU");
  EXPECT_EQ(j[1][1]["type"], "BlockRemoved");
  EXPECT_EQ(j[1][1]["block_hashes"], (json::array({5})));
  EXPECT_EQ(j[1][2]["type"], "AllBlocksCleared");
  EXPECT_EQ(j[2], 0);
}

TEST(KvEventsEncode, StoredRecordsThatDoNotChainStaySeparate) {
  const std::vector<KvEventItem> items = {
      stored(10, false, 0, {1}),
      stored(20, true, 99, {2}),  // its parent is not the record before it
      removed(10),
      stored(30, true, 20, {3}),  // a removed record sits between it and its parent
  };
  const json j = json::from_msgpack(encode_kv_event_batch(items, 1, 1.0, 0));
  ASSERT_EQ(j[1].size(), 4u);
  EXPECT_EQ(j[1][1]["parent_block_hash"], 99);
  EXPECT_EQ(j[1][3]["parent_block_hash"], 20);
  EXPECT_EQ(j[1][3]["block_hashes"], (json::array({30})));
}

TEST(KvEventsFrames, ThreeFramesWithABigEndianSequence) {
  const std::string m = frame_kv_event_message("kv@m", 258, "xy");
  EXPECT_EQ(hex(m), "01" "04" "6b76406d"                 // topic, more
                    "01" "08" "0000000000000102"          // sequence, more
                    "00" "02" "7879");                    // payload, last
  // A payload over 255 bytes takes the long form: flag 2 and an 8-byte size.
  const std::string big = frame_kv_event_message("", 0, std::string(300, 'a'));
  EXPECT_EQ(hex(big.substr(0, 2)), "0100");
  EXPECT_EQ(hex(big.substr(12, 9)), "02" "000000000000012c");
}

using namespace tnd_test_kv;

TEST(KvEventsPublisher, ASubscriberOnLoopbackReceivesStoredRemovedAndCleared) {
  KvEventRing ring(64, 2);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0; // any free port
  KvEventPublisher pub(cfg, "test-model", &ring);
  EXPECT_EQ(pub.topic(), "kv@test-model");
  ASSERT_GT(pub.port(), 0);

  const int fd = connect_to(pub.port());
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(subscribe(fd, "kv@"));
  wait_subscribers(pub, 1);

  const int32_t t1[2] = {11, 12}, t2[2] = {13, 14};
  ring.push_stored(101, false, 0, t1);
  ring.push_stored(102, true, 101, t2);
  Message m;
  ASSERT_TRUE(read_message(fd, m));
  EXPECT_EQ(m.topic, "kv@test-model");
  EXPECT_EQ(m.seq, 0u);
  // The two records may arrive in one batch or two, by when the publisher woke.
  std::vector<json> events(m.batch[1].begin(), m.batch[1].end());
  uint64_t next_seq = 1;
  auto hashes = [&] {
    size_t n = 0;
    for (const auto &e : events)
      n += e["block_hashes"].size();
    return n;
  };
  while (hashes() < 2) {
    ASSERT_TRUE(read_message(fd, m));
    EXPECT_EQ(m.seq, next_seq++);
    events.insert(events.end(), m.batch[1].begin(), m.batch[1].end());
  }
  EXPECT_EQ(events[0]["type"], "BlockStored");
  EXPECT_EQ(events[0]["block_hashes"][0], 101);
  EXPECT_EQ(events[0]["block_size"], 2);

  ring.push_removed(101);
  ASSERT_TRUE(read_message(fd, m));
  EXPECT_EQ(m.seq, next_seq++);
  EXPECT_EQ(m.batch[1][0]["type"], "BlockRemoved");
  EXPECT_EQ(m.batch[1][0]["block_hashes"], (json::array({101})));
  EXPECT_EQ(m.batch[2], 0);
  ::close(fd);
  EXPECT_NE(pub.prometheus("test-model").find("tnd_kv_events_messages_total{model_name=\"test-model\"} "),
            std::string::npos);
}

TEST(KvEventsPublisher, ASubscriberToAnotherTopicReceivesNothing) {
  KvEventRing ring(16, 1);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  cfg.topic = "kv@pod-a@m";
  KvEventPublisher pub(cfg, "m", &ring);
  const int other = connect_to(pub.port()), mine = connect_to(pub.port());
  ASSERT_GE(other, 0);
  ASSERT_GE(mine, 0);
  ASSERT_TRUE(subscribe(other, "kv@pod-b"));
  ASSERT_TRUE(subscribe(mine, "kv@pod-a"));
  wait_subscribers(pub, 2);
  ring.push_cleared();
  Message m;
  ASSERT_TRUE(read_message(mine, m));
  EXPECT_EQ(m.batch[1][0]["type"], "AllBlocksCleared");
  timeval tv{0, 200000};
  setsockopt(other, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  char b;
  EXPECT_LE(::recv(other, &b, 1, 0), 0) << "no frame for a topic it did not ask for";
  ::close(other);
  ::close(mine);
}

// max_connections bounds the open sockets: the newcomer is closed and counted,
// and the subscriber already connected still receives.
TEST(KvEventsPublisher, AConnectionPastTheLimitIsClosed) {
  KvEventRing ring(16, 1);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  cfg.max_connections = 1;
  KvEventPublisher pub(cfg, "m", &ring);
  const int mine = connect_to(pub.port());
  ASSERT_GE(mine, 0);
  ASSERT_TRUE(subscribe(mine, "kv@"));
  wait_subscribers(pub, 1);
  const int extra = connect_to(pub.port());
  ASSERT_GE(extra, 0) << "the kernel accepts it; the publisher closes it";
  char b;
  EXPECT_EQ(::recv(extra, &b, 1, 0), 0) << "closed with no greeting";
  EXPECT_EQ(pub.connections_refused(), 1u);
  ring.push_cleared();
  Message m;
  ASSERT_TRUE(read_message(mine, m));
  ::close(extra);
  ::close(mine);
}

// A subscriber that does not read is limited by bytes as well as by messages.
// With one message waiting, the next one that would pass max_queue_bytes is
// dropped for it and counted.
TEST(KvEventsPublisher, ASlowSubscriberIsLimitedByBytes) {
  KvEventRing ring(8192, 16);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  cfg.max_queue_bytes = 1; // every message is larger, so only one may wait
  KvEventPublisher pub(cfg, "m", &ring);
  const int fd = connect_to(pub.port());
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(subscribe(fd, "kv@"));
  wait_subscribers(pub, 1);
  // Never read. Each pass sends about 256 KiB, so the socket buffers fill and
  // messages start to wait in the publisher's own queue.
  const std::vector<int32_t> tokens(16, 7);
  for (int pass = 0; pass < 400 && pub.subscriber_drops() == 0; ++pass) {
    for (int i = 0; i < 4096; ++i)
      ring.push_stored(static_cast<uint64_t>(pass) * 4096 + i + 1, false, 0, tokens.data());
    std::this_thread::sleep_for(std::chrono::milliseconds(5 * KvEventPublisher::kPollMs));
  }
  EXPECT_GT(pub.subscriber_drops(), 0u);
  ::close(fd);
}

// A full ring loses a record. The publisher then sends AllBlocksCleared and not
// the records it still held, so no subscriber keeps a block whose removal was lost.
TEST(KvEventsPublisher, ADroppedRecordIsFollowedByAllBlocksCleared) {
  KvEventRing ring(2, 1);
  const int32_t t = 1;
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  KvEventPublisher pub(cfg, "m", &ring);
  const int fd = connect_to(pub.port());
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(subscribe(fd, ""));
  wait_subscribers(pub, 1);
  // The ring holds 2 records and the publisher drains it every kPollMs, so 64
  // pushes in a row overflow it.
  ASSERT_TRUE(ring.push_stored(3, false, 0, &t));
  bool dropped = false;
  for (int i = 0; i < 64 && !dropped; ++i)
    dropped = !ring.push_removed(3);
  ASSERT_TRUE(dropped);
  Message m;
  bool saw_cleared = false;
  for (int i = 0; i < 8 && !saw_cleared; ++i) {
    ASSERT_TRUE(read_message(fd, m));
    for (const auto &e : m.batch[1])
      saw_cleared = saw_cleared || e["type"] == "AllBlocksCleared";
  }
  EXPECT_TRUE(saw_cleared);
  EXPECT_GE(pub.resyncs(), 1u);
  ::close(fd);
}

// With no subscriber the publisher still empties the ring, so it never fills,
// but it encodes and counts no message. The first message a later subscriber
// receives has sequence 0.
TEST(KvEventsPublisher, NoSubscriberMeansNothingIsEncoded) {
  KvEventRing ring(4, 1);
  const int32_t t = 1;
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  KvEventPublisher pub(cfg, "m", &ring);
  for (uint64_t round = 0; round < 3; ++round) {
    for (uint64_t i = 0; i < 4; ++i)
      ring.push_stored(round * 4 + i + 1, false, 0, &t);
    std::this_thread::sleep_for(std::chrono::milliseconds(20 * KvEventPublisher::kPollMs));
  }
  EXPECT_EQ(ring.dropped(), 0u) << "the ring was emptied between rounds";
  EXPECT_EQ(pub.messages_sent(), 0u);
  EXPECT_EQ(pub.events_sent(), 0u);
  EXPECT_EQ(pub.resyncs(), 0u);

  const int fd = connect_to(pub.port());
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(subscribe(fd, "kv@"));
  wait_subscribers(pub, 1);
  ring.push_removed(99);
  Message m;
  ASSERT_TRUE(read_message(fd, m));
  EXPECT_EQ(m.seq, 0u);
  EXPECT_EQ(m.batch[1][0]["type"], "BlockRemoved");
  ::close(fd);
}

// Not run by default. It serves a real ZeroMQ subscriber for a check by hand:
//   TND_KV_INTEROP_PORT=5599 tnd_paged_core_tests --gtest_also_run_disabled_tests \
//       --gtest_filter=KvEventsPublisher.DISABLED_ServeARealZeroMqSubscriber
// It publishes one chained pair of stored records, one removed and one cleared
// every 100 ms for 8 s on tcp://127.0.0.1:<port>, topic kv@interop-model.
TEST(KvEventsPublisher, DISABLED_ServeARealZeroMqSubscriber) {
  const char *port = std::getenv("TND_KV_INTEROP_PORT");
  ASSERT_NE(port, nullptr);
  KvEventRing ring(256, 2);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = std::atoi(port);
  KvEventPublisher pub(cfg, "interop-model", &ring);
  for (int i = 0; i < 80; ++i) {
    const int32_t a[2] = {1, 2}, b[2] = {300, 70000};
    const uint64_t h = 0x1122334455667700ull + static_cast<uint64_t>(i);
    ring.push_stored(h, false, 0, a);
    ring.push_stored(h ^ 0xf000000000000000ull, true, h, b);
    ring.push_removed(h);
    if (i % 10 == 9)
      ring.push_cleared();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

TEST(KvEventsPublisher, ATakenPortIsRefusedAtConstruction) {
  KvEventRing ring(4, 1);
  KvEventsConfig cfg;
  cfg.enabled = true;
  cfg.port = 0;
  KvEventPublisher first(cfg, "m", &ring);
  KvEventsConfig second = cfg;
  second.port = first.port();
  KvEventRing ring2(4, 1);
#ifdef __linux__
  EXPECT_THROW(KvEventPublisher(second, "m", &ring2), std::runtime_error);
#else
  (void)second; // macOS lets SO_REUSEADDR share a listening port; the refusal is Linux's
#endif
}

// ---- session ids ------------------------------------------------------------

TEST(KvSessionTable, ATagGivesItsStringUntilItsSlotIsReused) {
  KvSessionTable t(4);
  ASSERT_EQ(t.slots(), 4u);
  ASSERT_TRUE(t.bind(10, "conv-a"));
  const uint32_t a = t.take(10);
  ASSERT_NE(a, 0u);
  EXPECT_EQ(t.take(10), 0u) << "a binding is consumed";
  EXPECT_EQ(t.take(11), 0u) << "an unbound request has no tag";
  std::string out;
  ASSERT_TRUE(t.lookup(a, &out));
  EXPECT_EQ(out, "conv-a");
  EXPECT_FALSE(t.lookup(0, &out));

  // Four more binds reuse every slot: the first tag no longer resolves.
  for (uint64_t r = 20; r < 24; ++r) ASSERT_TRUE(t.bind(r, "conv-" + std::to_string(r)));
  EXPECT_FALSE(t.lookup(a, &out));
  EXPECT_EQ(t.expired(), 1u);
  const uint32_t last = t.take(23);
  ASSERT_TRUE(t.lookup(last, &out));
  EXPECT_EQ(out, "conv-23");
}

TEST(KvSessionTable, AnEmptyOrOverlongIdIsNotKept) {
  KvSessionTable t(4);
  EXPECT_FALSE(t.bind(1, ""));
  EXPECT_EQ(t.refused(), 0u) << "no id is not a refusal";
  EXPECT_TRUE(t.bind(2, std::string(KvSessionTable::kMaxBytes, 's')));
  EXPECT_FALSE(t.bind(3, std::string(KvSessionTable::kMaxBytes + 1, 's')));
  EXPECT_EQ(t.refused(), 1u);
  EXPECT_EQ(t.take(3), 0u);
}

// The x-session-id header can hold any bytes. An id that is not UTF-8 would go
// out as a msgpack string a strict decoder refuses, with the whole message.
TEST(KvSessionTable, AnIdThatIsNotUtf8IsNotKept) {
  using tnd::server::kv_is_valid_utf8;
  EXPECT_TRUE(kv_is_valid_utf8("sess-1"));
  EXPECT_TRUE(kv_is_valid_utf8("\xd7\xa9\xe2\x82\xac\xf0\x9f\x98\x80")); // 2, 3 and 4 bytes
  EXPECT_FALSE(kv_is_valid_utf8("\xff"));
  EXPECT_FALSE(kv_is_valid_utf8("\x80")) << "a continuation byte alone";
  EXPECT_FALSE(kv_is_valid_utf8("\xc0\xaf")) << "overlong";
  EXPECT_FALSE(kv_is_valid_utf8("\xe0\x80\xaf")) << "overlong";
  EXPECT_FALSE(kv_is_valid_utf8("\xed\xa0\x80")) << "a surrogate";
  EXPECT_FALSE(kv_is_valid_utf8("\xf4\x90\x80\x80")) << "past U+10FFFF";
  EXPECT_FALSE(kv_is_valid_utf8("ab\xe2\x82")) << "cut short";
  KvSessionTable t(4);
  EXPECT_FALSE(t.bind(1, "sess\xff"));
  EXPECT_EQ(t.refused(), 1u);
  EXPECT_EQ(t.take(1), 0u);
  EXPECT_TRUE(t.bind(2, "\xd7\xa9"));
}

// Requests refused after bind never call take(). Their entries must not pile up.
TEST(KvSessionTable, BindingsThatAreNeverTakenAreBounded) {
  KvSessionTable t(8);
  for (uint64_t r = 1; r <= 1000; ++r) ASSERT_TRUE(t.bind(r, "s"));
  // The newest binding is still there; one from long ago is gone.
  EXPECT_NE(t.take(1000), 0u);
  EXPECT_EQ(t.take(1), 0u);
}

TEST(KvSessionSlots, OnePerHeldRequestTimesTheTurnover) {
  EXPECT_EQ(kv_session_slots(64, 192, 8), static_cast<size_t>((64 + 192) * 8));
  EXPECT_EQ(kv_session_slots(0, -5, 0), 1u);
}

// A stored event with a session carries the key `session_id`; one without it
// has the same eight keys as before. Blocks of two sessions never share an event.
TEST(KvEventsEncode, ASessionIdIsANinthKeyAndSplitsAChain) {
  std::vector<KvEventItem> items(3);
  for (int i = 0; i < 3; ++i) {
    items[i].rec.kind = tnd::KvEventKind::kStored;
    items[i].rec.hash = 100 + i;
    items[i].rec.has_parent = i > 0;
    items[i].rec.parent = 100 + i - 1;
    items[i].tokens = {i, i};
  }
  items[0].session = "conv-a";
  items[1].session = "conv-a";
  items[2].session = std::string(KvSessionTable::kMaxBytes, 'z'); // needs the 16-bit length form
  const json b = json::from_msgpack(encode_kv_event_batch(items, 2, 1.0, 0));
  ASSERT_EQ(b[1].size(), 2u);
  EXPECT_EQ(b[1][0]["session_id"], "conv-a");
  EXPECT_EQ(b[1][0]["block_hashes"].size(), 2u);
  EXPECT_EQ(b[1][0].size(), 9u);
  EXPECT_EQ(b[1][1]["session_id"].get<std::string>().size(), KvSessionTable::kMaxBytes);
  EXPECT_EQ(b[1][1]["parent_block_hash"], 101);

  items[0].session.clear();
  items[1].session.clear();
  const json c = json::from_msgpack(encode_kv_event_batch(items, 2, 1.0, 0));
  EXPECT_EQ(c[1][0].size(), 8u);
  EXPECT_FALSE(c[1][0].contains("session_id"));
}

} // namespace
} // namespace server
} // namespace tnd
