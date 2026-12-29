#pragma once

// The open engine's one static API key (made open by the owner on
// 2026-12-27). One shared secret, set at start from --api-key or QIX_API_KEY,
// checked on every route of a front end's table except TND_ROUTE_HEALTH.
//
// Both HTTP front ends hold one: the rank's server (csrc/server/http_server.cpp)
// and the node router (csrc/distributed/node_router.cpp). Each calls
// `static_key_admits` only when no identity provider of ADMISSION is loaded: a loaded
// provider decides who may call (csrc/server/identity_stage.h), and this check
// is then off. That is the only contract the paid identity providers rely on.
//
// What this is not: per-user sign-in, more than one key, keys per team,
// rotation without a restart, hashed keys read from a file, roles or audit.
// Those are paid identity providers. The key is never printed: not at start,
// not on a refusal, not in the request log.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "csrc/plugin_host/plugin_host.h"
#include "csrc/server/client_socket.h"
#include "csrc/server/identity_stage.h"
#include "csrc/server/request_id_http.h"
#include "csrc/server/static_key_rules.h"
#include "csrc/server/tnd_httplib.h"
#include "tnd/plugin/admission.h"
#include "tnd/plugin/events.h"

namespace tnd {
namespace server {

// True to go on. With no key set (empty `key`), or on a TND_ROUTE_HEALTH row,
// the request goes on with no work. Otherwise it must carry
// `Authorization: Bearer <key>`. A request that does not is answered 401 with
// `WWW-Authenticate: Bearer` and the OpenAI error shape, and the refusal is
// posted as TND_EV_SEC_ADMIT_REJECT with the route's path, as a provider's
// refusal is (identity_stage.h). `key` must have passed static_key_problem.
inline bool static_key_carries(const std::string &key, const httplib::Request &req) {
  const auto it = req.headers.find("Authorization");
  return it != req.headers.end() && static_key_bearer_matches(key, it->second);
}

inline void static_key_refuse(const char *path, size_t path_len, httplib::Response &res) {
  (void)tnd_ph_event_post(TND_EV_SEC_ADMIT_REJECT, 0, 0, path, path_len);
  res.status = 401;
  res.set_header("WWW-Authenticate", "Bearer");
  res.set_content(identity_error_body("a valid API key is required: send it as "
                                      "'Authorization: Bearer <key>'",
                                      "authentication_error"),
                  "application/json");
}

inline bool static_key_admits(const std::string &key, uint32_t route_class, const char *path,
                              const httplib::Request &req, httplib::Response &res) {
  if (key.empty() || route_class == TND_ROUTE_HEALTH) return true;
  if (static_key_carries(key, req)) return true;
  static_key_refuse(path, std::strlen(path), res);
  return false;
}

// The largest body a request without the key may still send and get a clean
// 401 from its route. Up to this size the body is read as usual, so the
// connection stays in step and a client with a wrong key sees the 401 (closing
// on an unread body can reset the connection before the client reads the
// answer). A security bound, not a tuning value: it caps the memory one
// unauthenticated request can make the server hold. 64 KiB is far more than
// any refused probe needs and small enough that many such requests cost little
// memory.
inline constexpr size_t kStaticKeyRefusedBodyMaxBytes = 64 * 1024;

// The check before cpp-httplib reads the body (request_id_http.h, PreBodyGate).
// True when the request was answered here: a request that expects a body
// (POST and the like; /health is a GET and never does), does not carry the key,
// and declares a body over kStaticKeyRefusedBodyMaxBytes or sends it chunked.
// It is answered 401 and its connection is closed after the answer, so the
// body is never read or held (t_close_after_response, client_socket.h). Every
// other request goes on to its route, whose own check (static_key_admits)
// refuses it after reading at most kStaticKeyRefusedBodyMaxBytes.
// Call it only when no identity provider of ADMISSION is loaded.
inline bool static_key_refuses_before_body(const std::string &key, const httplib::Request &req,
                                           httplib::Response &res) {
  if (key.empty() || !httplib::detail::expect_content(req)) return false;
  const bool large = httplib::detail::is_chunked_transfer_encoding(req.headers) ||
                     req.get_header_value_u64("Content-Length") > kStaticKeyRefusedBodyMaxBytes;
  if (!large || static_key_carries(key, req)) return false;
  // The client's path names the refusal: the route table has not been
  // consulted yet. cpp-httplib percent-decodes the path, so it can hold a
  // newline or a control byte; log_safe replaces every byte outside visible
  // ASCII with '?' and cuts it to kRefusedPathMaxBytes before an events
  // provider (or its log) sees it. 256 is a security bound on what a client
  // puts in an event, not a tuning value.
  constexpr size_t kRefusedPathMaxBytes = 256;
  const std::string path = log_safe(req.path, kRefusedPathMaxBytes);
  static_key_refuse(path.data(), path.size(), res);
  res.set_header("Connection", "close");
  t_close_after_response = true;
  return true;
}

} // namespace server
} // namespace tnd
