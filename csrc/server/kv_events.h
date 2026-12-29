// KV event publisher: tells KV-aware routers which prefix blocks this engine caches.
//
// The engine writes stored, removed and cleared records into a KvEventRing
// (csrc/core/kv_event_ring.h). One thread here drains the ring, encodes the
// records as vLLM encodes its KV cache events, and sends them to every
// subscriber. The step thread never encodes and never touches a socket.
//
// Wire format, read from vLLM main 1c7be15f (vllm/distributed/kv_events.py) and
// from the two llm-d decoders (llm-d-kv-cache 6fb79ac1, llm-d-router 780fd48d)
// on 2026-12-22:
//
//   one message = three frames
//     topic     UTF-8 text, "kv@<model>" unless the configuration names one
//     sequence  8 bytes, big-endian, 0 for the first message of this process
//     payload   msgpack array [ts, events, data_parallel_rank]
//   an event is a msgpack map whose first key is "type":
//     BlockStored      block_hashes, parent_block_hash, token_ids, block_size,
//                      lora_id (nil), medium ("GPU"), lora_name (nil)
//     BlockRemoved     block_hashes, medium ("GPU")
//     AllBlocksCleared (no other key)
//
// A hash is the low 64 bits of the block's chain hash, always written as a
// msgpack uint64. llm-d computes its own keys from token_ids and uses the hash
// only to match a later BlockRemoved, so the value needs to be stable, not equal
// to vLLM's. Consecutive stored records that chain (each one's parent is the
// record before it) go out as one BlockStored, as vLLM sends one per request.
//
// Transport. The publisher speaks ZMTP 3.0, the protocol of a ZeroMQ PUB socket,
// with the NULL security mechanism, over TCP. It binds and subscribers connect,
// which is the per-endpoint mode llm-d uses. The build has no ZeroMQ library:
// a PUB socket that only binds is one greeting, one READY command and framed
// writes, and a library would add a dependency to every package for that.
// Not implemented: connecting out to a subscriber that binds, the replay
// socket, ipc and inproc endpoints, CURVE and PLAIN.
//
// Off unless configured, and bound to loopback unless the endpoint names another
// address. Events are plain: they carry token ids. So the scheduler
// announces no block of a request that has a cache key, and the server refuses to
// start with events on and an identity provider loaded (http_server.cpp).
//
// A dropped record (full ring) leaves subscribers wrong in an unknown place.
// The publisher then discards what it holds and sends AllBlocksCleared, so every
// subscriber starts again from nothing. Blocks announced before the drop are not
// announced again; a router under-counts them until they are evicted.
#ifndef TND_SERVER_KV_EVENTS_H
#define TND_SERVER_KV_EVENTS_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <thread>
#include <vector>

#include "csrc/core/kv_event_ring.h"

namespace tnd {
namespace server {

// vLLM's --kv-events-config keys (vllm/config/kv_events.py). `endpoint` differs
// in its default: vLLM binds every interface, this binds loopback.
struct KvEventsConfig {
  bool enabled = false;
  std::string host = "127.0.0.1"; // "0.0.0.0" for "*"
  int port = 5557;                // vLLM's default port; 0 = any free port
  std::string topic;              // empty = "kv@<model>"
  // Messages kept for one slow subscriber. 100000 is vLLM's default for the same
  // key (vllm/config/kv_events.py), kept so one config means the same on both
  // engines; not tuned here.
  int64_t hwm = 100000;
  // Limits on what a reader can make the publisher hold. Both are TND keys
  // (vLLM has neither) and both defaults are UNMEASURED bounds, not tuned
  // values: llm-d connects one subscriber per router replica, and the largest
  // measured run sent 125 MB of events in total (plan §7.4).
  int max_connections = 16;                 // open TCP connections, handshake included
  int64_t max_queue_bytes = 64ll << 20;     // unsent bytes kept for one slow subscriber
  // Which server process of the node this is (0 for the first or only one). It
  // is the third field of every message, as vLLM's data_parallel_rank.
  int64_t data_parallel_rank = 0;
};

// Give copy `copy` of a node its own endpoint: port + copy, as vLLM's
// ZmqEventPublisher.offset_endpoint_port does for a data-parallel rank. Every
// copy of a replica or expert-parallel launch gets the same --kv-events-config,
// so without this the second copy cannot bind (measured 2026-12-28, plan §7.6).
// Port 0 (any free port) stays 0. Copy 0 is unchanged. Throws
// std::invalid_argument for a negative copy or a port past 65535.
void offset_kv_events_endpoint(KvEventsConfig &cfg, int64_t copy);

// Parse the JSON text of --kv-events-config. An empty text is the default (off).
// Throws std::invalid_argument, with the key at fault, for: text that is not a
// JSON object, a key of the wrong type, a publisher other than "zmq" or "null",
// an endpoint that is not tcp://host:port, a replay_endpoint (not implemented).
// `publisher: "null"` or `enable_kv_cache_events: false` gives enabled = false.
// buffer_steps and max_queue_size are accepted and not used: this publisher has
// no replay buffer and its queue is the ring.
KvEventsConfig parse_kv_events_config(const std::string &json_text);

// One record as the encoder takes it. `tokens` is empty unless kind is kStored.
// `session` is the session id a stored event carries, empty for none.
struct KvEventItem {
  KvEventRecord rec;
  std::vector<int32_t> tokens;
  std::string session;
};

// Session ids for KV events. vLLM's BlockStored has an optional `session_id`:
// the request body's `session_id`, a string that stays the same across the
// requests of one conversation. The engine carries a 32-bit tag per request and
// this table gives the tag its string, so no string crosses the engine lock.
//
//   HTTP thread   bind(req_id, id)   before the request is submitted
//   driver        take(req_id)       at admission; the tag goes to the engine
//   publisher     lookup(tag, &id)   when a stored record is encoded
//
// Bounded: `slots` strings are kept, each at most kMaxBytes long. A newer bind
// reuses the oldest slot, and a record whose slot was reused is published
// without a session id (counted in expired()). A longer id is not carried
// (counted in refused()); vLLM sets no limit, so this is a TND limit. An id
// that is not valid UTF-8 is not carried either (counted in refused()): it
// goes out as a msgpack string, and a strict decoder drops the whole message
// for one bad string. The `x-session-id` header can hold any bytes.
class KvSessionTable {
public:
  // A security bound on what one request can make the table hold, not a tuning value.
  static constexpr size_t kMaxBytes = 256;
  explicit KvSessionTable(size_t slots); // rounded up to a power of two, at least 2
  // False when the id is empty, longer than kMaxBytes or not valid UTF-8;
  // nothing is kept then.
  bool bind(uint64_t req_id, const std::string &session_id);
  // The tag bound to the request, or 0. The binding is consumed.
  uint32_t take(uint64_t req_id);
  // The tag's string. False when the tag is 0 or its slot was reused.
  bool lookup(uint32_t tag, std::string *out) const;
  size_t slots() const { return slots_.size(); }
  uint64_t refused() const { return refused_.load(std::memory_order_relaxed); }
  uint64_t expired() const { return expired_.load(std::memory_order_relaxed); }

private:
  struct Slot {
    uint32_t tag = 0;
    std::string id;
  };
  mutable std::mutex mu_;
  std::vector<Slot> slots_;
  std::unordered_map<uint64_t, uint32_t> waiting_; // req_id -> tag, until take()
  uint32_t next_tag_ = 1;
  std::atomic<uint64_t> refused_{0};
  mutable std::atomic<uint64_t> expired_{0};
};

// True when `s` is well-formed UTF-8 (RFC 3629: no overlong form, no surrogate,
// nothing past U+10FFFF). Pure.
bool kv_is_valid_utf8(const std::string &s);

// Slots the session table needs: one per request the engine can hold at once
// (running rows plus the admission queue), times `turnover`, the number of
// requests that may be admitted while one request is still storing blocks.
// The caller passes its own turnover. Derived, not measured.
size_t kv_session_slots(int max_num_seqs, int64_t queue_cap, int turnover);

// The msgpack payload of one batch. Pure. `ts` is Unix seconds.
std::string encode_kv_event_batch(const std::vector<KvEventItem> &items, int32_t block_size,
                                  double ts, int64_t data_parallel_rank);

// The three ZMTP frames of one message, ready to write to a subscriber. Pure.
std::string frame_kv_event_message(const std::string &topic, uint64_t seq,
                                   const std::string &payload);

// Records the ring must hold: the stored and removed records one step can write,
// times the steps that can pass while the publisher sleeps once. A step stores
// at most max_num_tokens / block_size + max_num_seqs blocks (each row can end
// one more block) and can evict as many to make room. `steps` is how many steps
// fit in one publisher sleep; the caller passes its own bound. Derived, not
// measured: whether a real load fills it is UNMEASURED, and a full ring is
// counted (dropped) and repaired with AllBlocksCleared.
size_t kv_event_ring_capacity(int max_num_tokens, int block_size, int max_num_seqs, int steps);

class KvEventPublisher {
public:
  // Binds the endpoint and starts the thread. Throws std::runtime_error when
  // the address cannot be bound. `ring` must outlive this object.
  // `sessions` may be null: stored events then carry no session id.
  KvEventPublisher(const KvEventsConfig &cfg, const std::string &model_name, KvEventRing *ring,
                   const KvSessionTable *sessions = nullptr);
  ~KvEventPublisher(); // stops the thread and closes every socket
  KvEventPublisher(const KvEventPublisher &) = delete;
  KvEventPublisher &operator=(const KvEventPublisher &) = delete;

  int port() const { return port_; } // the bound port (useful with port 0)
  const std::string &topic() const { return topic_; }

  uint64_t messages_sent() const { return messages_.load(std::memory_order_relaxed); }
  uint64_t events_sent() const { return events_.load(std::memory_order_relaxed); }
  uint64_t resyncs() const { return resyncs_.load(std::memory_order_relaxed); }
  uint64_t subscriber_drops() const { return sub_drops_.load(std::memory_order_relaxed); }
  int subscribers() const { return subscribers_.load(std::memory_order_relaxed); }
  // Connections closed at accept because max_connections were open, and
  // connections closed for misuse: no handshake within kHandshakeMs, or more
  // than kMaxTopics subscriptions.
  uint64_t connections_refused() const { return conn_refused_.load(std::memory_order_relaxed); }
  uint64_t connections_closed() const { return conn_closed_.load(std::memory_order_relaxed); }

  // tnd_kv_events_* families for GET /metrics, labelled with model_name.
  std::string prometheus(const std::string &model_name) const;

  // The publisher sleeps at most this long between two looks at the ring. It
  // sets how late an event can reach a router and how often the thread wakes.
  // UNMEASURED: the publisher's CPU share and the router's hit rate at other
  // sleeps were never compared.
  static constexpr int kPollMs = 2;
  // A connection must finish the ZMTP handshake within this time, so a peer
  // that only connects cannot hold one of max_connections for ever. A security
  // bound, not a tuning value. libzmq finishes the handshake in under 1 ms on
  // loopback; UNMEASURED over a WAN.
  static constexpr int kHandshakeMs = 5000;
  // Subscriptions one connection may hold. A security bound: a router
  // subscribes to one prefix per model, and this publisher has one topic.
  static constexpr size_t kMaxTopics = 16;

private:
  struct Conn;
  void run();
  void accept_new();
  bool service(Conn &c);           // false = close the connection
  bool wants(const Conn &c) const; // past the handshake and subscribed to a prefix of topic_
  void broadcast(const std::string &topic_frames_and_payload);

  KvEventsConfig cfg_;
  std::string topic_;
  KvEventRing *ring_;
  const KvSessionTable *sessions_ = nullptr;
  int listen_fd_ = -1;
  int port_ = 0;
  std::vector<std::unique_ptr<Conn>> conns_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  uint64_t seq_ = 0;
  uint64_t seen_dropped_ = 0;
  std::atomic<uint64_t> messages_{0}, events_{0}, resyncs_{0}, sub_drops_{0};
  std::atomic<uint64_t> conn_refused_{0}, conn_closed_{0};
  std::atomic<int> subscribers_{0};
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_KV_EVENTS_H
