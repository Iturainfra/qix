#include "csrc/server/kv_events.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "csrc/server/prom_render.h"

namespace tnd {
namespace server {

using json = nlohmann::json;

// ---- configuration --------------------------------------------------------

KvEventsConfig parse_kv_events_config(const std::string &json_text) {
  KvEventsConfig c;
  if (json_text.empty())
    return c;
  json j;
  try {
    j = json::parse(json_text);
  } catch (const std::exception &e) {
    throw std::invalid_argument(std::string("kv-events-config is not JSON: ") + e.what());
  }
  if (!j.is_object())
    throw std::invalid_argument("kv-events-config must be a JSON object");

  if (j.contains("enable_kv_cache_events")) {
    if (!j["enable_kv_cache_events"].is_boolean())
      throw std::invalid_argument("kv-events-config: 'enable_kv_cache_events' must be true or false");
    c.enabled = j["enable_kv_cache_events"].get<bool>();
  }
  if (j.contains("publisher") && !j["publisher"].is_null()) {
    if (!j["publisher"].is_string())
      throw std::invalid_argument("kv-events-config: 'publisher' must be \"zmq\" or \"null\"");
    const std::string p = j["publisher"].get<std::string>();
    if (p == "null")
      c.enabled = false;
    else if (p != "zmq")
      throw std::invalid_argument("kv-events-config: 'publisher' must be \"zmq\" or \"null\", got \"" + p +
                                  "\"");
  }
  if (j.contains("replay_endpoint") && !j["replay_endpoint"].is_null())
    throw std::invalid_argument(
        "kv-events-config: 'replay_endpoint' is not implemented (this publisher keeps no replay buffer)");
  if (j.contains("topic") && !j["topic"].is_null()) {
    if (!j["topic"].is_string())
      throw std::invalid_argument("kv-events-config: 'topic' must be a string");
    c.topic = j["topic"].get<std::string>();
    // A sanity bound on an operator value, not a tuning value: the topic goes
    // out in every message.
    if (c.topic.size() > 255)
      throw std::invalid_argument("kv-events-config: 'topic' is longer than 255 bytes");
  }
  if (j.contains("hwm") && !j["hwm"].is_null()) {
    if (!j["hwm"].is_number_integer() || j["hwm"].get<int64_t>() <= 0)
      throw std::invalid_argument("kv-events-config: 'hwm' must be a positive integer");
    c.hwm = j["hwm"].get<int64_t>();
  }
  if (j.contains("max_connections") && !j["max_connections"].is_null()) {
    if (!j["max_connections"].is_number_integer() || j["max_connections"].get<int64_t>() <= 0 ||
        j["max_connections"].get<int64_t>() > 65535)
      throw std::invalid_argument("kv-events-config: 'max_connections' must be an integer from 1 to 65535");
    c.max_connections = static_cast<int>(j["max_connections"].get<int64_t>());
  }
  if (j.contains("max_queue_bytes") && !j["max_queue_bytes"].is_null()) {
    if (!j["max_queue_bytes"].is_number_integer() || j["max_queue_bytes"].get<int64_t>() <= 0)
      throw std::invalid_argument("kv-events-config: 'max_queue_bytes' must be a positive integer");
    c.max_queue_bytes = j["max_queue_bytes"].get<int64_t>();
  }
  if (j.contains("endpoint") && !j["endpoint"].is_null()) {
    if (!j["endpoint"].is_string())
      throw std::invalid_argument("kv-events-config: 'endpoint' must be a string");
    const std::string e = j["endpoint"].get<std::string>();
    const std::string bad = "kv-events-config: 'endpoint' must be tcp://<IPv4 address or *>:<port>, got \"" +
                            e + "\"";
    if (e.rfind("tcp://", 0) != 0)
      throw std::invalid_argument(bad);
    const size_t colon = e.rfind(':');
    if (colon == std::string::npos || colon < 6 || colon + 1 >= e.size())
      throw std::invalid_argument(bad);
    std::string host = e.substr(6, colon - 6);
    const std::string port = e.substr(colon + 1);
    if (port.find_first_not_of("0123456789") != std::string::npos || port.size() > 5)
      throw std::invalid_argument(bad);
    const int p = std::stoi(port);
    if (p > 65535)
      throw std::invalid_argument(bad);
    if (host == "*")
      host = "0.0.0.0";
    else if (host == "localhost")
      host = "127.0.0.1";
    in_addr a{};
    if (inet_pton(AF_INET, host.c_str(), &a) != 1)
      throw std::invalid_argument(bad);
    c.host = host;
    c.port = p;
  }
  return c;
}

size_t kv_event_ring_capacity(int max_num_tokens, int block_size, int max_num_seqs, int steps) {
  const size_t b = static_cast<size_t>(block_size > 0 ? block_size : 1);
  const size_t stored = static_cast<size_t>(max_num_tokens > 0 ? max_num_tokens : 0) / b +
                        static_cast<size_t>(max_num_seqs > 0 ? max_num_seqs : 0);
  const size_t per_step = 2 * stored + 1; // as many removed as stored, and one cleared
  return per_step * static_cast<size_t>(steps > 0 ? steps : 1);
}

// ---- msgpack --------------------------------------------------------------

namespace {

void be(std::string &o, uint64_t v, int bytes) {
  for (int i = bytes - 1; i >= 0; --i)
    o += static_cast<char>((v >> (8 * i)) & 0xff);
}

void mp_array(std::string &o, size_t n) {
  if (n < 16) {
    o += static_cast<char>(0x90 | n);
  } else if (n < 65536) {
    o += static_cast<char>(0xdc);
    be(o, n, 2);
  } else {
    o += static_cast<char>(0xdd);
    be(o, n, 4);
  }
}

void mp_str(std::string &o, const char *s, size_t n) {
  if (n < 32) {
    o += static_cast<char>(0xa0 | n);
  } else if (n < 256) {
    o += static_cast<char>(0xd9); // str8
    o += static_cast<char>(n);
  } else {
    o += static_cast<char>(0xda); // str16: a session id is at most 256 bytes
    o += static_cast<char>((n >> 8) & 0xff);
    o += static_cast<char>(n & 0xff);
  }
  o.append(s, n);
}
void mp_str(std::string &o, const char *s) { mp_str(o, s, std::strlen(s)); }
void mp_str(std::string &o, const std::string &s) { mp_str(o, s.data(), s.size()); }

// The smallest unsigned form, as msgspec writes an int.
void mp_uint(std::string &o, uint64_t v) {
  if (v < 128) {
    o += static_cast<char>(v);
  } else if (v < 256) {
    o += static_cast<char>(0xcc);
    be(o, v, 1);
  } else if (v < 65536) {
    o += static_cast<char>(0xcd);
    be(o, v, 2);
  } else if (v <= 0xffffffffull) {
    o += static_cast<char>(0xce);
    be(o, v, 4);
  } else {
    o += static_cast<char>(0xcf);
    be(o, v, 8);
  }
}

void mp_int(std::string &o, int64_t v) {
  if (v >= 0) {
    mp_uint(o, static_cast<uint64_t>(v));
  } else if (v >= -32) {
    o += static_cast<char>(v);
  } else {
    o += static_cast<char>(0xd3);
    be(o, static_cast<uint64_t>(v), 8);
  }
}

// A hash is always uint64 on the wire, never a shorter form: llm-d-kv-cache's
// decoder takes a hash only as a 64-bit integer or as bytes.
void mp_hash(std::string &o, uint64_t h) {
  o += static_cast<char>(0xcf);
  be(o, h, 8);
}

const char kNil = static_cast<char>(0xc0);

} // namespace

std::string encode_kv_event_batch(const std::vector<KvEventItem> &items, int32_t block_size,
                                  double ts, int64_t data_parallel_rank) {
  // Group stored records that chain into one event: [first, last] index ranges.
  struct Ev {
    size_t first, last;
  };
  std::vector<Ev> evs;
  for (size_t i = 0; i < items.size(); ++i) {
    const KvEventRecord &r = items[i].rec;
    if (r.kind == KvEventKind::kStored && !evs.empty()) {
      const KvEventRecord &prev = items[evs.back().last].rec;
      if (prev.kind == KvEventKind::kStored && evs.back().last + 1 == i && r.has_parent &&
          r.parent == prev.hash && items[i].session == items[evs.back().last].session) {
        evs.back().last = i;
        continue;
      }
    }
    evs.push_back({i, i});
  }

  std::string o;
  o.reserve(64 + items.size() * (24 + 3 * static_cast<size_t>(block_size)));
  mp_array(o, 3);
  o += static_cast<char>(0xcb); // float64
  uint64_t bits;
  std::memcpy(&bits, &ts, sizeof bits);
  be(o, bits, 8);
  mp_array(o, evs.size());
  for (const Ev &e : evs) {
    const KvEventRecord &r = items[e.first].rec;
    if (r.kind == KvEventKind::kStored) {
      const size_t n = e.last - e.first + 1;
      const std::string &session = items[e.first].session;
      o += static_cast<char>(session.empty() ? 0x88 : 0x89); // map of 8, or 9 with session_id
      mp_str(o, "type");
      mp_str(o, "BlockStored");
      mp_str(o, "block_hashes");
      mp_array(o, n);
      for (size_t i = e.first; i <= e.last; ++i)
        mp_hash(o, items[i].rec.hash);
      mp_str(o, "parent_block_hash");
      if (r.has_parent)
        mp_hash(o, r.parent);
      else
        o += kNil;
      mp_str(o, "token_ids");
      mp_array(o, n * static_cast<size_t>(block_size));
      for (size_t i = e.first; i <= e.last; ++i)
        for (int32_t t : items[i].tokens)
          mp_int(o, t);
      mp_str(o, "block_size");
      mp_int(o, block_size);
      mp_str(o, "lora_id");
      o += kNil;
      mp_str(o, "medium");
      mp_str(o, "GPU");
      mp_str(o, "lora_name");
      o += kNil;
      if (!session.empty()) {
        mp_str(o, "session_id");
        mp_str(o, session);
      }
    } else if (r.kind == KvEventKind::kRemoved) {
      o += static_cast<char>(0x83); // map of 3
      mp_str(o, "type");
      mp_str(o, "BlockRemoved");
      mp_str(o, "block_hashes");
      mp_array(o, 1);
      mp_hash(o, r.hash);
      mp_str(o, "medium");
      mp_str(o, "GPU");
    } else {
      o += static_cast<char>(0x81); // map of 1
      mp_str(o, "type");
      mp_str(o, "AllBlocksCleared");
    }
  }
  mp_int(o, data_parallel_rank);
  return o;
}

// ---- ZMTP 3.0 -------------------------------------------------------------

namespace {

// One ZMTP frame: flags, size (1 byte, or 8 when the body is over 255), body.
void zmtp_frame(std::string &o, const char *body, size_t n, bool more) {
  const bool lng = n > 255;
  o += static_cast<char>((more ? 0x01 : 0x00) | (lng ? 0x02 : 0x00));
  if (lng)
    be(o, n, 8);
  else
    o += static_cast<char>(n);
  o.append(body, n);
}

// The 64-byte greeting: signature, version 3.0, mechanism "NULL", not a server.
std::string zmtp_greeting() {
  std::string g(64, '\0');
  g[0] = static_cast<char>(0xff);
  g[8] = 0x01;
  g[9] = 0x7f;
  g[10] = 0x03; // major
  g[11] = 0x00; // minor
  std::memcpy(&g[12], "NULL", 4);
  return g;
}

// The READY command of a PUB socket.
std::string zmtp_ready() {
  std::string body;
  body += static_cast<char>(5);
  body += "READY";
  body += static_cast<char>(11);
  body += "Socket-Type";
  be(body, 3, 4);
  body += "PUB";
  std::string o;
  o += static_cast<char>(0x04); // a command, short size
  o += static_cast<char>(body.size());
  o += body;
  return o;
}

bool set_nonblocking(int fd) {
  const int fl = fcntl(fd, F_GETFL, 0);
  return fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
}

} // namespace

std::string frame_kv_event_message(const std::string &topic, uint64_t seq, const std::string &payload) {
  std::string o;
  o.reserve(topic.size() + payload.size() + 32);
  zmtp_frame(o, topic.data(), topic.size(), true);
  std::string s;
  be(s, seq, 8);
  zmtp_frame(o, s.data(), s.size(), true);
  zmtp_frame(o, payload.data(), payload.size(), false);
  return o;
}

struct KvEventPublisher::Conn {
  int fd = -1;
  enum { kGreeting, kHandshake, kReady } stage = kGreeting;
  std::string in;                  // bytes read and not parsed yet
  std::deque<std::string> out;     // whole writes waiting; out_off bytes of the first are sent
  size_t out_off = 0;
  size_t out_handshake = 0;        // greeting and READY entries still in `out`, always at its front
  size_t out_messages = 0;         // event messages among `out`
  size_t out_bytes = 0;            // bytes of those event messages, the part already sent included
  std::chrono::steady_clock::time_point opened; // when accept returned it
  std::vector<std::string> topics; // subscribed prefixes
  std::string partial;             // frames of an incoming multi-frame message (ignored content)
};

// ---- session ids -----------------------------------------------------------

KvSessionTable::KvSessionTable(size_t slots) {
  size_t n = 2;
  while (n < slots) n <<= 1;
  slots_.resize(n);
}

bool kv_is_valid_utf8(const std::string &s) {
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      ++i;
      continue;
    }
    // The lead byte gives the length and the range of the second byte. The
    // second-byte range is what rules out overlong forms (E0, F0), surrogates
    // (ED) and code points past U+10FFFF (F4).
    size_t len;
    unsigned char lo = 0x80, hi = 0xbf;
    if (c >= 0xc2 && c <= 0xdf) {
      len = 2;
    } else if (c >= 0xe0 && c <= 0xef) {
      len = 3;
      if (c == 0xe0) lo = 0xa0;
      if (c == 0xed) hi = 0x9f;
    } else if (c >= 0xf0 && c <= 0xf4) {
      len = 4;
      if (c == 0xf0) lo = 0x90;
      if (c == 0xf4) hi = 0x8f;
    } else {
      return false; // a continuation byte, C0, C1, or F5 and above
    }
    if (i + len > n)
      return false;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if (c1 < lo || c1 > hi)
      return false;
    for (size_t k = 2; k < len; ++k)
      if ((static_cast<unsigned char>(s[i + k]) & 0xc0) != 0x80)
        return false;
    i += len;
  }
  return true;
}

bool KvSessionTable::bind(uint64_t req_id, const std::string &session_id) {
  if (session_id.empty())
    return false;
  if (session_id.size() > kMaxBytes || !kv_is_valid_utf8(session_id)) {
    refused_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::lock_guard<std::mutex> lk(mu_);
  if (next_tag_ == 0) next_tag_ = 1; // 0 means "no session"
  const uint32_t tag = next_tag_++;
  Slot &s = slots_[tag & (slots_.size() - 1)];
  s.tag = tag;
  s.id = session_id;
  // A request refused after bind never reaches take(). Drop such entries once
  // there are more than the slots can back; each has lost its slot by then or
  // is about to.
  if (waiting_.size() >= slots_.size()) {
    for (auto it = waiting_.begin(); it != waiting_.end();)
      it = slots_[it->second & (slots_.size() - 1)].tag == it->second ? std::next(it) : waiting_.erase(it);
  }
  waiting_[req_id] = tag;
  return true;
}

uint32_t KvSessionTable::take(uint64_t req_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = waiting_.find(req_id);
  if (it == waiting_.end())
    return 0;
  const uint32_t tag = it->second;
  waiting_.erase(it);
  return tag;
}

bool KvSessionTable::lookup(uint32_t tag, std::string *out) const {
  if (tag == 0)
    return false;
  std::lock_guard<std::mutex> lk(mu_);
  const Slot &s = slots_[tag & (slots_.size() - 1)];
  if (s.tag != tag) {
    expired_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  *out = s.id;
  return true;
}

void offset_kv_events_endpoint(KvEventsConfig &cfg, int64_t copy) {
  if (copy < 0)
    throw std::invalid_argument("kv events: the copy index must not be negative");
  cfg.data_parallel_rank = copy;
  if (copy == 0 || cfg.port == 0)
    return;
  if (cfg.port + copy > 65535)
    throw std::invalid_argument("kv events: port " + std::to_string(cfg.port) + " + copy " +
                                std::to_string(copy) + " is past 65535");
  cfg.port += static_cast<int>(copy);
}

size_t kv_session_slots(int max_num_seqs, int64_t queue_cap, int turnover) {
  const int64_t held = std::max<int64_t>(1, max_num_seqs) + std::max<int64_t>(0, queue_cap);
  return static_cast<size_t>(held * std::max(1, turnover));
}

KvEventPublisher::KvEventPublisher(const KvEventsConfig &cfg, const std::string &model_name,
                                   KvEventRing *ring, const KvSessionTable *sessions)
    : cfg_(cfg), topic_(cfg.topic.empty() ? "kv@" + model_name : cfg.topic), ring_(ring),
      sessions_(sessions) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0)
    throw std::runtime_error(std::string("kv events: socket: ") + std::strerror(errno));
  const int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(cfg.port));
  inet_pton(AF_INET, cfg.host.c_str(), &a.sin_addr);
  // The listen backlog only holds connections between two accept passes (one
  // every kPollMs); max_connections bounds what stays open. UNMEASURED.
  if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0 ||
      ::listen(listen_fd_, 16) != 0 || !set_nonblocking(listen_fd_)) {
    const std::string why = std::strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("kv events: cannot bind tcp://" + cfg.host + ":" +
                             std::to_string(cfg.port) + ": " + why);
  }
  socklen_t len = sizeof a;
  getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&a), &len);
  port_ = ntohs(a.sin_port);
  seen_dropped_ = ring_->dropped();
  thread_ = std::thread([this] { run(); });
}

KvEventPublisher::~KvEventPublisher() {
  stop_.store(true, std::memory_order_relaxed);
  if (thread_.joinable())
    thread_.join();
  for (auto &c : conns_)
    ::close(c->fd);
  if (listen_fd_ >= 0)
    ::close(listen_fd_);
}

void KvEventPublisher::accept_new() {
  for (;;) {
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0)
      return;
    // A full table refuses the newcomer; the readers already connected keep
    // their place.
    if (conns_.size() >= static_cast<size_t>(cfg_.max_connections)) {
      conn_refused_.fetch_add(1, std::memory_order_relaxed);
      ::close(fd);
      continue;
    }
    if (!set_nonblocking(fd)) {
      ::close(fd);
      continue;
    }
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    auto c = std::make_unique<Conn>();
    c->fd = fd;
    c->opened = std::chrono::steady_clock::now();
    c->out.push_back(zmtp_greeting());
    c->out_handshake = 1;
    conns_.push_back(std::move(c));
  }
}

// Read what the subscriber sent, advance its handshake, record its
// subscriptions, and write what is waiting. False closes the connection.
bool KvEventPublisher::service(Conn &c) {
  char buf[4096];
  for (;;) {
    const ssize_t n = ::recv(c.fd, buf, sizeof buf, 0);
    if (n > 0) {
      c.in.append(buf, static_cast<size_t>(n));
      // A security bound: a subscriber sends a greeting and short
      // subscriptions, nothing near 1 MiB.
      if (c.in.size() > (1u << 20))
        return false;
      continue;
    }
    if (n == 0)
      return false;
    if (errno == EAGAIN || errno == EWOULDBLOCK)
      break;
    if (errno == EINTR)
      continue;
    return false;
  }

  if (c.stage == Conn::kGreeting && c.in.size() >= 64) {
    if (static_cast<unsigned char>(c.in[0]) != 0xff || static_cast<unsigned char>(c.in[9]) != 0x7f ||
        static_cast<unsigned char>(c.in[10]) < 3 || std::memcmp(&c.in[12], "NULL\0", 5) != 0)
      return false; // not ZMTP 3 with the NULL mechanism
    c.in.erase(0, 64);
    c.out.push_back(zmtp_ready()); // no event message is queued before kReady, so it sits at the front
    ++c.out_handshake;
    c.stage = Conn::kHandshake;
  }
  while (c.stage != Conn::kGreeting && c.in.size() >= 2) {
    const unsigned char flags = static_cast<unsigned char>(c.in[0]);
    const bool lng = (flags & 0x02) != 0;
    size_t head = 2, size = static_cast<unsigned char>(c.in[1]);
    if (lng) {
      if (c.in.size() < 9)
        break;
      uint64_t s = 0;
      for (int i = 1; i <= 8; ++i)
        s = (s << 8) | static_cast<unsigned char>(c.in[i]);
      if (s > (1u << 20))
        return false;
      head = 9;
      size = static_cast<size_t>(s);
    }
    if (c.in.size() < head + size)
      break;
    const std::string body = c.in.substr(head, size);
    c.in.erase(0, head + size);
    const bool command = (flags & 0x04) != 0;
    if (c.stage == Conn::kHandshake) {
      if (!command || body.size() < 6 || body.compare(0, 6, std::string("\x05READY", 6)) != 0)
        return false;
      c.stage = Conn::kReady;
      subscribers_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    // ZMTP 3.0 sends a subscription as a message whose first byte is 1
    // (subscribe) or 0 (cancel); 3.1 sends the commands SUBSCRIBE and CANCEL.
    std::string topic;
    int op = -1;
    if (command) {
      if (body.compare(0, 10, std::string("\x09SUBSCRIBE", 10)) == 0) {
        op = 1;
        topic = body.substr(10);
      } else if (body.compare(0, 7, std::string("\x06""CANCEL", 7)) == 0) {
        op = 0;
        topic = body.substr(7);
      }
    } else if (!body.empty() && (flags & 0x01) == 0) {
      op = static_cast<unsigned char>(body[0]) <= 1 ? body[0] : -1;
      topic = body.substr(1);
    }
    if (op == 1) {
      // A prefix longer than the topic can never match it, and a second copy of
      // a prefix adds nothing. Neither is kept.
      if (topic.size() <= topic_.size() &&
          std::find(c.topics.begin(), c.topics.end(), topic) == c.topics.end()) {
        if (c.topics.size() >= kMaxTopics) {
          conn_closed_.fetch_add(1, std::memory_order_relaxed);
          return false;
        }
        c.topics.push_back(topic);
      }
    } else if (op == 0) {
      for (size_t i = 0; i < c.topics.size(); ++i)
        if (c.topics[i] == topic) {
          c.topics.erase(c.topics.begin() + static_cast<std::ptrdiff_t>(i));
          break;
        }
    }
  }

  while (!c.out.empty()) {
    const std::string &m = c.out.front();
#ifdef MSG_NOSIGNAL
    const int fl = MSG_NOSIGNAL;
#else
    const int fl = 0; // macOS: SO_NOSIGPIPE is set on the socket
#endif
    const ssize_t n = ::send(c.fd, m.data() + c.out_off, m.size() - c.out_off, fl);
    if (n < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK)
        break;
      if (errno == EINTR)
        continue;
      return false;
    }
    c.out_off += static_cast<size_t>(n);
    if (c.out_off == m.size()) {
      if (c.out_handshake > 0) {
        --c.out_handshake;
      } else {
        --c.out_messages;
        c.out_bytes -= m.size();
      }
      c.out.pop_front(); // `m` is gone after this line
      c.out_off = 0;
    }
  }
  return true;
}

bool KvEventPublisher::wants(const Conn &c) const {
  if (c.stage != Conn::kReady)
    return false;
  for (const std::string &t : c.topics)
    if (topic_.compare(0, t.size(), t) == 0)
      return true;
  return false;
}

void KvEventPublisher::broadcast(const std::string &message) {
  for (auto &c : conns_) {
    if (!wants(*c))
      continue;
    // A subscriber that does not read keeps at most hwm messages and at most
    // max_queue_bytes bytes; the rest are dropped for it alone, as a PUB socket
    // does. The sequence shows it the gap. The byte limit is the one that
    // bounds memory: one message holds every record of a drain pass, so its
    // size has no fixed bound. A subscriber with nothing waiting always takes
    // the message, whatever its size.
    if (static_cast<int64_t>(c->out_messages) >= cfg_.hwm ||
        (c->out_messages > 0 &&
         static_cast<int64_t>(c->out_bytes + message.size()) > cfg_.max_queue_bytes)) {
      sub_drops_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    c->out.push_back(message);
    ++c->out_messages;
    c->out_bytes += message.size();
  }
}

void KvEventPublisher::run() {
  std::vector<KvEventItem> items;
  std::vector<pollfd> fds;
  while (!stop_.load(std::memory_order_relaxed)) {
    fds.clear();
    fds.push_back({listen_fd_, POLLIN, 0});
    for (auto &c : conns_)
      fds.push_back({c->fd, static_cast<short>(POLLIN | (c->out.empty() ? 0 : POLLOUT)), 0});
    ::poll(fds.data(), static_cast<nfds_t>(fds.size()), kPollMs);

    accept_new();
    const auto now = std::chrono::steady_clock::now();
    for (size_t i = 0; i < conns_.size();) {
      const bool late = conns_[i]->stage != Conn::kReady &&
                        now - conns_[i]->opened > std::chrono::milliseconds(kHandshakeMs);
      if (late)
        conn_closed_.fetch_add(1, std::memory_order_relaxed);
      if (!late && service(*conns_[i])) {
        ++i;
        continue;
      }
      if (conns_[i]->stage == Conn::kReady)
        subscribers_.fetch_sub(1, std::memory_order_relaxed);
      ::close(conns_[i]->fd);
      conns_.erase(conns_.begin() + static_cast<std::ptrdiff_t>(i));
    }

    // No connection would take a message: empty the ring so it does not fill,
    // and encode nothing. A PUB socket drops a message nobody subscribes to, so
    // a subscriber that arrives later misses the same records either way. A
    // drop seen now needs no AllBlocksCleared: no subscriber holds state yet.
    // The check is a loop over at most max_connections entries on this thread.
    if (std::none_of(conns_.begin(), conns_.end(),
                     [this](const std::unique_ptr<Conn> &c) { return wants(*c); })) {
      ring_->drain(ring_->capacity(), [](const KvEventRecord &, const int32_t *) {});
      seen_dropped_ = ring_->dropped();
      continue;
    }

    items.clear();
    ring_->drain(ring_->capacity(), [&](const KvEventRecord &r, const int32_t *t) {
      KvEventItem it;
      it.rec = r;
      if (t != nullptr)
        it.tokens.assign(t, t + ring_->block_size());
      if (r.session != 0 && sessions_ != nullptr)
        sessions_->lookup(r.session, &it.session);
      items.push_back(std::move(it));
    });
    // Read after the drain: a record dropped before this point is one the
    // records above may depend on, so they go and one cleared record replaces them.
    const uint64_t dropped = ring_->dropped();
    if (dropped != seen_dropped_) {
      seen_dropped_ = dropped;
      items.clear();
      KvEventItem cleared;
      cleared.rec.kind = KvEventKind::kCleared;
      items.push_back(std::move(cleared));
      resyncs_.fetch_add(1, std::memory_order_relaxed);
    }
    if (items.empty())
      continue;
    const double ts = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
                          .count();
    broadcast(frame_kv_event_message(topic_, seq_++,
                                     encode_kv_event_batch(items, ring_->block_size(), ts,
                                                           cfg_.data_parallel_rank)));
    messages_.fetch_add(1, std::memory_order_relaxed);
    events_.fetch_add(items.size(), std::memory_order_relaxed);
    for (auto &c : conns_)
      service(*c); // write now; a failed connection is closed on the next pass
  }
}

std::string KvEventPublisher::prometheus(const std::string &model_name) const {
  const std::string m = "{model_name=\"" + prom_escape_label(model_name) + "\"} ";
  std::string o;
  const auto fam = [&](const char *name, const char *type, const char *help, uint64_t v) {
    o += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n" + name + m +
         std::to_string(v) + "\n";
  };
  fam("tnd_kv_events_messages_total", "counter",
      "KV event messages published (one batch each). Since process start.", messages_sent());
  fam("tnd_kv_events_records_total", "counter",
      "Stored, removed and cleared records published. Since process start.", events_sent());
  fam("tnd_kv_events_ring_dropped_total", "counter",
      "Records dropped because the event ring was full. Each drop is followed by AllBlocksCleared.",
      ring_->dropped());
  fam("tnd_kv_events_resyncs_total", "counter",
      "AllBlocksCleared messages sent after a dropped record.", resyncs());
  fam("tnd_kv_events_subscriber_dropped_total", "counter",
      "Messages not queued for a subscriber that held hwm unsent messages or max_queue_bytes unsent bytes.",
      subscriber_drops());
  fam("tnd_kv_events_connections_refused_total", "counter",
      "Connections closed at accept because max_connections were open.", connections_refused());
  fam("tnd_kv_events_connections_closed_total", "counter",
      "Connections closed for no handshake within 5 s or for too many subscriptions.",
      connections_closed());
  fam("tnd_kv_events_subscribers", "gauge", "Subscribers connected and past the handshake.",
      static_cast<uint64_t>(subscribers()));
  if (sessions_ != nullptr) {
    fam("tnd_kv_events_session_refused_total", "counter",
        "Requests whose session id was not carried: longer than 256 bytes or not valid UTF-8.", sessions_->refused());
    fam("tnd_kv_events_session_expired_total", "counter",
        "Stored records published without their session id: the table slot was reused.",
        sessions_->expired());
  }
  return o;
}

} // namespace server
} // namespace tnd
