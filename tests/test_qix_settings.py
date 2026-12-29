"""The QIX_ settings in tnd.serve (python/tnd/qix_settings.py), the same cases as
tests/test_serve_auto.cpp ``QixSettings.*`` for the C++ launcher. CPU only, no torch."""

import importlib.util
import os
import subprocess
import sys

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "python", "tnd", "qix_settings.py")
_spec = importlib.util.spec_from_file_location("qix_settings_under_test", _PATH)
qs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = qs
_spec.loader.exec_module(qs)


def _row(r, name):
    return next(row for row in r.table if row.name == name)


def _flag(argv, flag):
    return qs._last_value(argv, flag)


def test_model_from_env():
    r = qs.resolve([], {"QIX_MODEL": "Qwen/Qwen3-8B"})
    assert _flag(r.argv, "--model") == "Qwen/Qwen3-8B"
    assert _row(r, "model").source == "env QIX_MODEL"
    none = qs.resolve([], {})
    assert _flag(none.argv, "--model") is None and _row(none, "model").source == "default"


def test_host_from_env_and_loopback_by_default():
    r = qs.resolve([], {"QIX_HOST": "0.0.0.0"})
    assert _flag(r.argv, "--host") == "0.0.0.0" and _row(r, "host").source == "env QIX_HOST"
    d = qs.resolve([], {})
    assert (_row(d, "host").value, _row(d, "host").source) == ("127.0.0.1", "default")


@pytest.mark.parametrize("bad", ["0", "65536", "80a", "-1", " 80", "+80"])
def test_port_from_env_and_a_bad_port_is_refused(bad):
    r = qs.resolve([], {"QIX_PORT": "9001"})
    assert _flag(r.argv, "--port") == "9001" and _row(r, "port").source == "env QIX_PORT"
    assert _row(qs.resolve([], {}), "port").value == "8000"
    assert "QIX_PORT" in qs.resolve([], {"QIX_PORT": bad}).error


def test_cache_dir_from_env_fills_only_unset_cache_variables():
    r = qs.resolve(["--model", "m"], {"QIX_CACHE_DIR": "/cache/qix", "TRITON_CACHE_DIR": "/mine/triton"})
    assert r.cache_dir == "/cache/qix" and _row(r, "cache-dir").source == "env QIX_CACHE_DIR"
    assert r.env["TND_STARTUP_CACHE_DIR"] == "/cache/qix/startup"
    assert r.env["FLASHINFER_WORKSPACE_BASE"] == "/cache/qix/flashinfer"
    assert r.env["TORCHINDUCTOR_CACHE_DIR"] == "/cache/qix/inductor"
    assert "TRITON_CACHE_DIR" not in r.env
    assert r.env["QIX_CACHE_DIR"] == "/cache/qix"  # every process started gets the resolved value
    f = qs.resolve(["--cache-dir", "/c", "--model", "m", "--cache-dir=/d"], {})
    assert f.cache_dir == "/d" and f.argv == ["--model", "m"] and f.env["QIX_CACHE_DIR"] == "/d"


def test_cache_dir_default_is_xdg_cache_home_qix():
    d = qs.resolve([], {"HOME": "/home/u"})
    assert (d.cache_dir, _row(d, "cache-dir").source) == ("/home/u/.cache/qix", "default")
    assert d.env["TND_CUDA_HOME_CACHE"] == "/home/u/.cache/qix/cuda-home"
    assert d.env["QIX_CACHE_DIR"] == "/home/u/.cache/qix"
    assert qs.resolve([], {"HOME": "/home/u", "XDG_CACHE_HOME": "/x"}).cache_dir == "/x/qix"


def test_python_entry_refuses_a_bad_port_with_exit_2():
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, QIX_PORT="abc", PYTHONPATH=os.path.join(root, "python"))
    env.pop("TND_AUTOCONFIG_CHILD", None)
    p = subprocess.run([sys.executable, "-m", "tnd.serve", "--model", "m"], env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 2, p.stderr
    assert "QIX_PORT must be a port number" in p.stderr


def test_args_are_shell_split_and_come_before_the_command_line():
    env = {"QIX_ARGS": "--max-num-seqs 64 --served-model-name 'my model' --x \"a \\\"b\\\"\""}
    r = qs.resolve(["--model", "m", "--max-num-seqs", "8"], env)
    assert r.argv == ["--max-num-seqs", "64", "--served-model-name", "my model", "--x", 'a "b"',
                      "--model", "m", "--max-num-seqs", "8"]
    assert _flag(r.argv, "--max-num-seqs") == "8"
    assert _row(r, "extra args").source == "env QIX_ARGS"
    assert "QIX_ARGS" in qs.resolve([], {"QIX_ARGS": '--a "open'}).error
    # The quoting cases the C++ shell_split is tested on give the same words here.
    import shlex
    assert shlex.split("a'b c'd '' \\ x") == ["ab cd", "", " x"]


def test_flag_beats_env():
    env = {"QIX_MODEL": "env-model", "QIX_HOST": "0.0.0.0", "QIX_PORT": "9001",
           "QIX_CACHE_DIR": "/env-cache", "QIX_ARGS": "--port 9002"}
    r = qs.resolve(["--model", "flag-model", "--host=10.0.0.1", "--cache-dir", "/flag-cache"], env)
    assert _flag(r.argv, "--model") == "flag-model" and _row(r, "model").source == "flag"
    assert _flag(r.argv, "--host") == "10.0.0.1" and _row(r, "host").source == "flag"
    assert r.cache_dir == "/flag-cache"
    assert _flag(r.argv, "--port") == "9002" and _row(r, "port").source == "env QIX_ARGS"
    c = qs.resolve(["--port", "9003"], env)
    assert _flag(c.argv, "--port") == "9003" and _row(c, "port").source == "flag"


def test_log_lines_name_sources_and_never_print_the_token():
    env = {"QIX_PORT": "9100", "HF_TOKEN": "hf_secret_test", "HF_HOME": "/cache/huggingface"}
    out = qs.lines(qs.resolve(["--model", "m"], env), env)
    assert "settings: model = m (flag)" in out
    assert "settings: port = 9100 (env QIX_PORT)" in out
    assert "settings: host = 127.0.0.1 (default)" in out
    assert "settings: HF_TOKEN set (value not printed); passed through unchanged" in out
    assert "settings: HF_HOME = /cache/huggingface; passed through unchanged" in out
    assert not any("hf_secret_test" in line for line in out)


def test_the_api_key_leaves_the_argv_and_is_never_printed():
    env = {"QIX_API_KEY": "ENVSENTINEL", "QIX_ARGS": "--api-key ARGSSENTINEL --max-num-seqs 4"}
    r = qs.resolve(["--model", "m", "--api-key=FLAGSENTINEL"], env)
    assert r.error == "" and r.api_key == "FLAGSENTINEL" and _row(r, "api-key").source == "flag"
    assert r.argv == ["--max-num-seqs", "4", "--model", "m"]
    assert not any("SENTINEL" in line for line in qs.lines(r, env))
    a = qs.resolve(["--model", "m"], env)
    assert (a.api_key, _row(a, "api-key").source) == ("ARGSSENTINEL", "env QIX_ARGS")
    e = qs.resolve([], {"QIX_API_KEY": "ENVSENTINEL"})
    assert (e.api_key, _row(e, "api-key").source) == ("ENVSENTINEL", "env QIX_API_KEY")
    assert _row(e, "api-key").value == "set (value not printed)"
    none = qs.resolve([], {})
    assert none.api_key == "" and _row(none, "api-key").source == "default"
    assert "--api-key is empty" in qs.resolve(["--api-key", ""], {}).error
    assert qs.join_hiding_api_key(["--api-key", "K", "--x", "--api-key=K"]) == \
        "--api-key <set> --x --api-key=<set>"


@pytest.mark.parametrize("argv", [["--api", "SENTINEL"], ["--api-ke=SENTINEL"], ["--ap", "SENTINEL"]])
def test_a_shortened_key_flag_is_refused(argv):
    # argparse in tnd.serve takes a unique prefix as the full flag; every stripper matches the
    # full name only, so a prefix is refused (static_key_rules.h, kGuardedFlags).
    r = qs.resolve(argv, {})
    assert "is short for --api-key" in r.error and "SENTINEL" not in r.error
    assert "is short for --api-key" in qs.resolve([], {"QIX_ARGS": "--api SENTINEL"}).error
    assert qs.resolve(["--a", "1", "--api-keys", "x", "--auto-config"], {}).error == ""


@pytest.mark.parametrize("tok", ["--ssl-cert", "--ssl-key=k.pem", "--ssl-c"])
def test_a_shortened_tls_flag_is_refused(tok):
    assert "is short for --ssl-" in qs.resolve([tok, "x"], {}).error


def test_an_empty_key_variable_is_refused():
    assert "QIX_API_KEY is set but empty" in qs.resolve([], {"QIX_API_KEY": ""}).error
    assert qs.resolve(["--api-key", "K"], {"QIX_API_KEY": ""}).error == ""


@pytest.mark.parametrize("key,ok", [("k-1_A.b~", True), ("", False), ("two words", False),
                                    ("tab\tkey", False), ("caf\u00e9", False),
                                    ("k" * 4096, True), ("k" * 4097, False),
                                    ("abc%41def", False), ("abc%zz", False)])
def test_api_key_rules_match_the_cpp_servers(key, ok):
    assert (qs.api_key_problem(key) == "") is ok


def test_python_entry_refuses_a_bad_key_without_printing_it():
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, QIX_API_KEY="BAD SENTINEL", PYTHONPATH=os.path.join(root, "python"))
    env.pop("TND_AUTOCONFIG_CHILD", None)
    p = subprocess.run([sys.executable, "-m", "tnd.serve", "--model", "m"], env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 2, p.stderr
    assert "QIX_API_KEY" in p.stderr and "SENTINEL" not in p.stderr + p.stdout
