"""tnd.serve checks --ssl-certfile / --ssl-keyfile before the model loads (serve.py
precheck_tls_files), so a bad pair is refused in seconds, and a key protected by a passphrase is
refused without a terminal prompt. CPU only."""

import shutil
import subprocess

import pytest

from tnd.serve import attach_tls, precheck_tls_files

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="no openssl command")


@pytest.fixture()
def pair(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return cert, key


def test_a_good_pair_passes_and_no_flags_is_no_tls(pair):
    assert precheck_tls_files(*pair) is None
    assert precheck_tls_files(None, None) is None


def test_one_flag_alone_or_a_missing_file_is_refused(pair, tmp_path):
    cert, _ = pair
    assert "go together" in precheck_tls_files(cert, None)
    assert "cannot be loaded" in precheck_tls_files(cert, tmp_path / "missing.pem")
    assert "cannot be loaded" in precheck_tls_files(cert, cert)  # a certificate is not a key


def test_a_key_with_a_passphrase_is_refused_without_a_prompt(pair, tmp_path):
    _, key = pair
    enc = tmp_path / "enc.pem"
    subprocess.run(["openssl", "pkey", "-in", str(key), "-aes256", "-passout", "pass:secret",
                    "-out", str(enc)], check=True, capture_output=True)
    why = precheck_tls_files(pair[0], enc)
    assert why is not None and "passphrase" in why and "secret" not in why


def test_a_build_without_openssl_is_refused_before_the_model_loads(pair):
    # _serve_tnd passes _tnd_server.HTTP_TLS_BUILT (C++ kHttpTlsBuilt) right after the import.
    assert "no TLS" in precheck_tls_files(*pair, tls_built=False)
    assert precheck_tls_files(*pair, tls_built=True) is None
    assert precheck_tls_files(None, None, tls_built=False) is None, "no flags: nothing to refuse"


def test_attach_tls_stops_with_exit_code_2(capsys):
    # SystemExit("text") would exit 1; a refused TLS flag exits 2 like every other refused flag.
    with pytest.raises(SystemExit) as e:
        attach_tls(object(), "cert.pem", None)
    assert e.value.code == 2 and "go together" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        attach_tls(object(), "cert.pem", "key.pem")   # no set_tls: an old _tnd_server build
    assert e.value.code == 2 and "no TLS setter" in capsys.readouterr().err
