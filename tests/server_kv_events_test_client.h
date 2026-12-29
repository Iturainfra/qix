// A ZMTP 3.0 SUB client over a plain TCP socket, for tests of the KV event
// publisher (csrc/server/kv_events.h). It speaks only what a subscriber must:
// the greeting, READY, one subscription, and reading three-frame messages.
#ifndef TND_TESTS_SERVER_KV_EVENTS_TEST_CLIENT_H
#define TND_TESTS_SERVER_KV_EVENTS_TEST_CLIENT_H

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "csrc/server/kv_events.h"

namespace tnd_test_kv {

using json = nlohmann::json;
using tnd::server::KvEventPublisher;

inline int connect_to(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  timeval tv{5, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  return fd;
}
inline bool read_n(int fd, std::string &out, size_t n) {
  out.assign(n, '\0');
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(fd, &out[got], n - got, 0);
    if (r <= 0)
      return false;
    got += static_cast<size_t>(r);
  }
  return true;
}
// One frame: its flags and body.
inline bool read_frame(int fd, unsigned char &flags, std::string &body) {
  std::string h;
  if (!read_n(fd, h, 2))
    return false;
  flags = static_cast<unsigned char>(h[0]);
  size_t n = static_cast<unsigned char>(h[1]);
  if (flags & 0x02) {
    std::string rest;
    if (!read_n(fd, rest, 7))
      return false;
    n = static_cast<unsigned char>(h[1]);
    for (unsigned char c : rest)
      n = (n << 8) | c;
  }
  return read_n(fd, body, n);
}
// Greeting, READY and one subscription. Leaves the socket ready for messages.
inline bool subscribe(int fd, const std::string &prefix) {
  std::string g(64, '\0');
  g[0] = static_cast<char>(0xff);
  g[8] = 1;
  g[9] = 0x7f;
  g[10] = 3;
  std::memcpy(&g[12], "NULL", 4);
  std::string ready = std::string("\x04\x19\x05READY\x0bSocket-Type", 20) + std::string("\0\0\0\x03", 4) + "SUB";
  std::string sub;
  sub += '\0';
  sub += static_cast<char>(prefix.size() + 1);
  sub += '\x01';
  sub += prefix;
  const std::string all = g + ready + sub;
  if (::send(fd, all.data(), all.size(), 0) != static_cast<ssize_t>(all.size()))
    return false;
  std::string peer;
  unsigned char flags = 0;
  std::string body;
  return read_n(fd, peer, 64) && static_cast<unsigned char>(peer[0]) == 0xff && peer[10] == 3 &&
         std::memcmp(&peer[12], "NULL", 4) == 0 && read_frame(fd, flags, body) && (flags & 0x04) &&
         body.find("Socket-Type") != std::string::npos && body.substr(body.size() - 3) == "PUB";
}
struct Message {
  std::string topic;
  uint64_t seq = 0;
  json batch;
};
inline bool read_message(int fd, Message &m) {
  unsigned char f = 0;
  std::string seq, payload;
  if (!read_frame(fd, f, m.topic) || !(f & 1) || !read_frame(fd, f, seq) || !(f & 1) || seq.size() != 8 ||
      !read_frame(fd, f, payload) || (f & 1))
    return false;
  m.seq = 0;
  for (unsigned char c : seq)
    m.seq = (m.seq << 8) | c;
  m.batch = json::from_msgpack(payload);
  return true;
}
inline void wait_subscribers(const KvEventPublisher &p, int n) {
  for (int i = 0; i < 2000 && p.subscribers() < n; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ASSERT_EQ(p.subscribers(), n);
  // The subscription frame follows READY; give the publisher two of its polls to read it.
  std::this_thread::sleep_for(std::chrono::milliseconds(10 * KvEventPublisher::kPollMs));
}

} // namespace tnd_test_kv

#endif // TND_TESTS_SERVER_KV_EVENTS_TEST_CLIENT_H
