#pragma once

// The rules of the open engine's one static API key: which strings
// can be a key, and how a client's `Authorization` value is compared with it.
// No dependency beyond the C++ library, so tnd-serve, which links no HTTP
// library, refuses a bad key with the same words the servers use. The check a
// front end runs on a request is csrc/server/static_key.h.

#include <cstddef>
#include <string>

namespace tnd {
namespace server {

// The environment variable every process reads the key from. tnd-serve takes
// --api-key off the children's command lines and passes the key here, so it is
// not in their `ps` line.
inline constexpr const char *kApiKeyEnv = "QIX_API_KEY";

// The refusal when QIX_API_KEY is set to the empty string. An empty variable is
// most often a secret file that was not there (`QIX_API_KEY="$(cat f)"`), so it
// stops the start rather than serving every route open; --api-key "" is
// refused the same way.
inline constexpr const char *kApiKeyEnvEmpty =
    "QIX_API_KEY is set but empty: put the key in it, or unset it to serve with no key";

// The secret-bearing flags that are taken off a command line by their exact
// name only. tnd.serve's parser (argparse) also takes any unique prefix of a
// flag, so `--api SECRET` would reach it as --api-key while every stripper and
// reader missed it. A launcher refuses such a prefix instead
// (abbreviated_guarded_flag).
// --ssl-certfile and --ssl-keyfile are here too: tnd-serve gives them to the
// public listener only, by their full names (launch.cpp strip_tls_flags).
inline constexpr const char *kGuardedFlags[] = {"--api-key", "--ssl-certfile", "--ssl-keyfile"};

// The first token of `argv` that is a shortened form of a guarded flag: a
// strict prefix of it at least four characters long (`--ap`, `--api-ke`),
// alone or before `=`. Shorter prefixes (`--a`) match several tnd.serve flags,
// which argparse refuses itself. Empty when there is none. Only the flag part
// is returned, never a value.
template <class Argv> inline std::string abbreviated_guarded_flag(const Argv &argv) {
  for (const auto &tok_any : argv) {
    const std::string tok(tok_any);
    if (tok.rfind("--", 0) != 0) continue;
    const std::string name = tok.substr(0, tok.find('='));
    if (name.size() < 4) continue;
    for (const char *flag : kGuardedFlags) {
      const std::string f(flag);
      if (name.size() < f.size() && f.compare(0, name.size(), name) == 0) return name;
    }
  }
  return "";
}

inline std::string abbreviated_guarded_flag_problem(const std::string &name) {
  for (const char *flag : kGuardedFlags) {
    const std::string f(flag);
    if (name.size() < f.size() && f.compare(0, name.size(), name) == 0)
      return name + " is short for " + f + ": write " + f +
             " in full (tnd-serve finds and moves this flag only by its full name)";
  }
  return "";
}

// The longest key accepted. A security bound, not a tuning value: a bearer
// token past it is refused at start, not cut, because a key that does not fit
// is a configuration error. 4096 bytes is well past any generated token (a
// 256-bit key in base64 is 44 bytes) and keeps the header under cpp-httplib's
// 8 KiB line limit (CPPHTTPLIB_HEADER_MAX_LENGTH).
inline constexpr size_t kApiKeyMaxBytes = 4096;

// Empty when `key` can be a key; else why not. The reason never quotes the key.
// A key is printable ASCII with no space (0x21 to 0x7e): it goes in an HTTP
// header unquoted, and a key with a space, a tab, a newline or a control byte
// is almost always a paste or quoting mistake.
//
// A key holds no '%' either. cpp-httplib v0.18.3 percent-decodes every request
// header value before a handler reads it (`detail::parse_header`, the same
// fact request_id_http.h notes), so a client that sends `Bearer a%41` reaches
// the check as `Bearer aA`. A key with a '%' would then match no client and
// shut every one out; it is refused at start instead.
inline std::string static_key_problem(const std::string &key) {
  if (key.empty()) return "is empty";
  if (key.size() > kApiKeyMaxBytes)
    return "is longer than " + std::to_string(kApiKeyMaxBytes) + " bytes";
  for (const unsigned char c : key)
    if (c < 0x21 || c > 0x7e)
      return "holds a space, a control byte or a byte outside printable ASCII";
  if (key.find('%') != std::string::npos)
    return "holds '%': the HTTP server percent-decodes the Authorization header, so no client "
           "could send this key back unchanged";
  return "";
}

// Compare the token a client sent with the key, in time that depends on the
// key's length only: every byte of the key is read whatever the token holds,
// and a token of another length is refused after the same walk, with no early
// exit.
inline bool static_key_equal(const std::string &key, const char *tok, size_t tok_len) {
  volatile unsigned char diff = tok_len == key.size() ? 0 : 1;
  for (size_t i = 0; i < key.size(); ++i) {
    const unsigned char t = i < tok_len ? static_cast<unsigned char>(tok[i]) : 0;
    diff = static_cast<unsigned char>(diff | (t ^ static_cast<unsigned char>(key[i])));
  }
  return diff == 0;
}

// True when the `Authorization` value is `Bearer <key>`. The scheme is matched
// in any letter case (RFC 7235); one or more spaces follow it; the token is the
// rest of the value. Any other scheme (Basic, none) is refused.
inline bool static_key_bearer_matches(const std::string &key, const std::string &header) {
  static constexpr char kScheme[] = "bearer";
  constexpr size_t n = sizeof(kScheme) - 1;
  // The scheme is not secret: a wrong one is refused at once. Only the token is
  // compared in key-length time.
  if (header.size() <= n) return false;
  for (size_t i = 0; i < n; ++i) {
    char c = header[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (c != kScheme[i]) return false;
  }
  size_t at = n;
  if (header[at] != ' ') return false;
  while (at < header.size() && header[at] == ' ') ++at;
  return static_key_equal(key, header.data() + at, header.size() - at);
}

// The start-up sentence for a front end that holds `key_set` and has, or has
// not, an identity provider loaded. Empty when there is nothing to say (no key,
// no provider). The key itself is never part of it. A key set next to a loaded
// provider is a warning: the provider replaces the key, which is not checked,
// and an operator who left it set may think it still guards the port.
inline std::string static_key_start_line(bool key_set, bool provider_loaded) {
  if (key_set && provider_loaded)
    return "WARNING: api key: an admission identity provider is loaded, so it decides who may "
           "call; --api-key / QIX_API_KEY is set but NOT checked. Remove it, or unload the "
           "provider to use the key";
  if (key_set)
    return "api key: on; every route needs 'Authorization: Bearer <key>' except /health";
  return "";
}

} // namespace server
} // namespace tnd
