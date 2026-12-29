// The client socket of the connection an HTTP worker is serving, shared by the
// engine and the node router.
//
// cpp-httplib 0.18.3 gives a handler no way to ask whether its client is still
// connected; only a chunked content provider can, through
// DataSink::is_writable. process_and_close_socket is the library's virtual seam
// for a connection (its SSLServer overrides it the same way), so the server
// below records the socket on the worker's thread and the handler peeks at it.
// Both servers use it: a request whose client hung up must free its slot, not
// wait for the copy.
#ifndef TND_SERVER_CLIENT_SOCKET_H
#define TND_SERVER_CLIENT_SOCKET_H

#include "csrc/server/tnd_httplib.h"

#include <chrono>
#include <mutex>
#include <string>

#include <poll.h>

// How often a path with nothing to send checks that its client is still
// connected. Also the granularity at which a freed descriptor is noticed.
inline constexpr int kClientCheckMs = 200;

// The socket of the connection this HTTP worker thread is serving;
// INVALID_SOCKET on any other thread.
inline thread_local socket_t t_client_sock = INVALID_SOCKET;

// Set by a handler that answered a request whose body it did not read (the
// static API key's pre-body refusal, static_key.h). The connection then closes
// after this response: the unread body is never parsed as a next request.
inline thread_local bool t_close_after_response = false;

// httplib::Server whose worker threads know their client's socket. The body is
// Server's own, between the two writes of t_client_sock, plus the
// t_close_after_response check after each request.
class ClientSocketServer final : public httplib::Server {
  bool process_and_close_socket(socket_t sock) override {
    std::string remote_addr, local_addr;
    int remote_port = 0, local_port = 0;
    httplib::detail::get_remote_ip_and_port(sock, remote_addr, remote_port);
    httplib::detail::get_local_ip_and_port(sock, local_addr, local_port);
    t_client_sock = sock;
    const bool ret = httplib::detail::process_server_socket(
        svr_sock_, sock, keep_alive_max_count_, keep_alive_timeout_sec_,
        read_timeout_sec_, read_timeout_usec_, write_timeout_sec_,
        write_timeout_usec_,
        [&](httplib::Stream &strm, bool close_connection,
            bool &connection_closed) {
          t_close_after_response = false;
          const bool ok = process_request(strm, remote_addr, remote_port, local_addr,
                                          local_port, close_connection,
                                          connection_closed, nullptr);
          if (t_close_after_response) connection_closed = true;
          return ok;
        });
    t_client_sock = INVALID_SOCKET;
    httplib::detail::shutdown_socket(sock);
    httplib::detail::close_socket(sock);
    return ret;
  }
};

// True while this worker serves a TLS connection (ClientSocketTlsServer).
inline thread_local bool t_client_tls = false;

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
// The TLS twin of ClientSocketServer: an httplib::Server whose connections are
// TLS, with the client socket recorded the same way. It is not a subclass of
// httplib::SSLServer: SSLServer keeps its SSL_CTX and the connection body
// private, so this class owns its own context and repeats the body of
// SSLServer::process_and_close_socket (cpp-httplib 0.18.3, httplib.h) between
// the two writes of t_client_sock, plus the t_close_after_response check. A
// cpp-httplib upgrade updates both bodies.
//
// The context is SSLServer's: TLS 1.2 at least, no compression, the
// certificate chain and the PEM key from two files. No client certificate is
// asked for, and an encrypted key is not supported: the context's passphrase
// callback gives OpenSSL no passphrase, so such a key fails to load at once
// with a plain message. OpenSSL's default would prompt on the terminal, and a
// server started from an interactive shell would wait there.
class ClientSocketTlsServer final : public httplib::Server {
public:
  // Loads the certificate chain and the key. On failure is_valid() is false
  // and load_error() holds OpenSSL's reason.
  ClientSocketTlsServer(const std::string &cert_path, const std::string &key_path) {
    ctx_ = SSL_CTX_new(TLS_server_method());
    if (ctx_ == nullptr) {
      error_ = "SSL_CTX_new failed: " + openssl_reason();
      return;
    }
    SSL_CTX_set_options(ctx_, SSL_OP_NO_COMPRESSION | SSL_OP_NO_SESSION_RESUMPTION_ON_RENEGOTIATION);
    // A protocol floor, not a tuning value: RFC 8996 deprecates TLS 1.0 and 1.1.
    SSL_CTX_set_min_proto_version(ctx_, TLS1_2_VERSION);
    SSL_CTX_set_default_passwd_cb(ctx_, [](char *, int, int, void *) { return 0; });
    if (SSL_CTX_use_certificate_chain_file(ctx_, cert_path.c_str()) != 1)
      error_ = "cannot load the certificate chain " + cert_path + ": " + openssl_reason();
    else if (SSL_CTX_use_PrivateKey_file(ctx_, key_path.c_str(), SSL_FILETYPE_PEM) != 1)
      error_ = "cannot load the private key " + key_path + ": " + openssl_reason() +
               " (a key protected by a passphrase is not supported: give the key unencrypted, "
               "readable only by the server's user)";
    else if (SSL_CTX_check_private_key(ctx_) != 1)
      error_ = "the private key " + key_path + " does not match the certificate " + cert_path +
               ": " + openssl_reason();
    if (!error_.empty()) {
      SSL_CTX_free(ctx_);
      ctx_ = nullptr;
    }
  }
  ~ClientSocketTlsServer() override {
    if (ctx_) SSL_CTX_free(ctx_);
  }
  bool is_valid() const override { return ctx_ != nullptr; }
  const std::string &load_error() const { return error_; }

private:
  static std::string openssl_reason() {
    const unsigned long e = ERR_get_error();
    if (e == 0) return "no reason given";
    char buf[256];
    ERR_error_string_n(e, buf, sizeof buf);
    ERR_clear_error();
    return buf;
  }

  // The TLS handshake, bounded. cpp-httplib's own accept
  // (ssl_connect_or_accept_nonblocking) waits up to the read timeout for each
  // handshake message: 300 s on a rank, 1800 s on the router. A client that
  // connects and sends nothing then holds a worker that long, and stop() waits
  // for it. This loop waits in the slices keep_alive() uses
  // (CPPHTTPLIB_KEEPALIVE_TIMEOUT_CHECK_INTERVAL_USECOND), gives up after
  // keep_alive_timeout_sec_ in all (the time an idle connection may hold a
  // worker), and stops as soon as stop() has closed the listening socket.
  bool accept_bounded(socket_t sock, SSL *ssl) const {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(keep_alive_timeout_sec_);
    int res = 0;
    while ((res = SSL_accept(ssl)) != 1) {
      const int err = SSL_get_error(ssl, res);
      if (err != SSL_ERROR_WANT_READ && err != SSL_ERROR_WANT_WRITE) return false;
      for (;;) {
        if (svr_sock_ == INVALID_SOCKET) return false; // stop() closed the listener
        const ssize_t ready =
            err == SSL_ERROR_WANT_READ
                ? httplib::detail::select_read(sock, 0,
                                               CPPHTTPLIB_KEEPALIVE_TIMEOUT_CHECK_INTERVAL_USECOND)
                : httplib::detail::select_write(
                      sock, 0, CPPHTTPLIB_KEEPALIVE_TIMEOUT_CHECK_INTERVAL_USECOND);
        if (ready > 0) break;
        if (ready < 0 || std::chrono::steady_clock::now() >= deadline) return false;
      }
    }
    return true;
  }

  bool process_and_close_socket(socket_t sock) override {
    auto ssl = httplib::detail::ssl_new(
        sock, ctx_, ctx_mutex_, [&](SSL *ssl2) { return accept_bounded(sock, ssl2); },
        [](SSL *) { return true; });
    bool ret = false;
    if (ssl) {
      std::string remote_addr, local_addr;
      int remote_port = 0, local_port = 0;
      httplib::detail::get_remote_ip_and_port(sock, remote_addr, remote_port);
      httplib::detail::get_local_ip_and_port(sock, local_addr, local_port);
      t_client_sock = sock;
      t_client_tls = true;
      ret = httplib::detail::process_server_socket_ssl(
          svr_sock_, ssl, sock, keep_alive_max_count_, keep_alive_timeout_sec_,
          read_timeout_sec_, read_timeout_usec_, write_timeout_sec_, write_timeout_usec_,
          [&](httplib::Stream &strm, bool close_connection, bool &connection_closed) {
            t_close_after_response = false;
            const bool ok = process_request(strm, remote_addr, remote_port, local_addr, local_port,
                                            close_connection, connection_closed,
                                            [&](httplib::Request &req) { req.ssl = ssl; });
            if (t_close_after_response) connection_closed = true; // as in ClientSocketServer
            return ok;
          });
      t_client_sock = INVALID_SOCKET;
      t_client_tls = false;
      httplib::detail::ssl_delete(ctx_mutex_, ssl, sock, ret);
    }
    httplib::detail::shutdown_socket(sock);
    httplib::detail::close_socket(sock);
    return ret;
  }

  SSL_CTX *ctx_ = nullptr;
  std::mutex ctx_mutex_;
  std::string error_;
};
#endif // CPPHTTPLIB_OPENSSL_SUPPORT

// True when this build can serve TLS (CMake TND_HTTP_TLS found OpenSSL).
inline constexpr bool kHttpTlsBuilt =
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    true;
#else
    false;
#endif

// A TLS client that hung up. A plain socket's peek reads 0 at the peer's FIN.
// Under TLS the client's close_notify alert usually arrives before the FIN and
// sits unread, so a peek returns 1 byte and would call a gone client alive.
// Linux reports the FIN itself as POLLRDHUP, unread bytes or not; other systems
// fall back to the peek.
inline bool tls_client_alive(socket_t sock) {
#ifdef POLLRDHUP
  struct pollfd p{};
  p.fd = sock;
  p.events = POLLIN | POLLRDHUP;
  const int n = ::poll(&p, 1, 0);
  if (n < 0) return false;
  if (n == 0) return true;
  if (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) return false;
#endif
  return httplib::detail::is_socket_alive(sock);
}

// One non-blocking peek at this worker's client socket: the same
// is_socket_alive the streaming path reaches through DataSink::is_writable.
inline bool client_connected() {
  if (t_client_sock == INVALID_SOCKET) return true;
  return t_client_tls ? tls_client_alive(t_client_sock)
                      : httplib::detail::is_socket_alive(t_client_sock);
}

#endif // TND_SERVER_CLIENT_SOCKET_H
