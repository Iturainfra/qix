// A self-signed certificate for the TLS tests (--ssl-certfile, --ssl-keyfile).
#pragma once

#include <cstdlib>
#include <string>

#include <unistd.h>

namespace tnd::test {

// A self-signed certificate for 127.0.0.1, made by the openssl command line in
// a fresh directory. Empty when the command is missing (the test then skips).
struct TestCert {
  std::string dir, cert, key;
  TestCert() {
    char tmpl[] = "/tmp/tnd-tls-XXXXXX";
    if (!::mkdtemp(tmpl)) return;
    dir = tmpl;
    const std::string c = dir + "/cert.pem", k = dir + "/key.pem";
    const std::string cmd = "openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=127.0.0.1 "
                            "-addext subjectAltName=IP:127.0.0.1 -keyout '" + k + "' -out '" + c +
                            "' >/dev/null 2>&1";
    if (std::system(cmd.c_str()) == 0) {
      cert = c;
      key = k;
    }
  }
  ~TestCert() {
    if (!dir.empty()) std::system(("rm -rf '" + dir + "'").c_str());
  }
};


} // namespace tnd::test
