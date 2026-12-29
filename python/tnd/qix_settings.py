"""The QIX_ settings, for a ``python -m tnd.serve`` that serves without ``tnd-serve``.

One set of environment variables that ``tnd-serve`` / ``qix-serve``, ``python -m tnd.serve`` and
``tnd-serve-launch`` read (docs/user/configuration.md). ``tnd-serve`` resolves them first
(``csrc/serve_auto/qix_settings.cpp``) and starts every process with the result as plain flags.
This module resolves them the same way for a ``tnd.serve`` that serves by itself: ``tnd-serve`` is
not installed, or ``--no-auto-config`` keeps the launch here. The two are tested on the same cases
(``tests/test_qix_settings.py``, ``tests/test_serve_auto.cpp`` ``QixSettings.*``).

    QIX_MODEL      --model, when no flag gives it
    QIX_HOST       --host, when no flag gives it (default 127.0.0.1: loopback only)
    QIX_PORT       --port, when no flag gives it (default 8000)
    QIX_CACHE_DIR  --cache-dir, when no flag gives it (default ${XDG_CACHE_HOME:-~/.cache}/qix):
                   the parent of the startup/, flashinfer/, triton/, inductor/ and cuda-home/
                   caches (each only when its own variable is unset). Every process started gets
                   QIX_CACHE_DIR set to the resolved directory.
    QIX_ARGS       more flags, split like a POSIX shell (``shlex.split``; never a shell expansion),
                   placed BEFORE the command line so a command-line flag wins (argparse keeps the
                   last occurrence)
    QIX_API_KEY    --api-key, when no flag gives it: the open engine's one static API key
                   (``csrc/server/static_key.h``). Taken OFF the argv and put in QIX_API_KEY for this
                   process and every process it starts, so no command line or log line holds it.
                   The settings table says only whether it is set.

A flag always wins over the environment. HF_TOKEN and HF_HOME are not read here: the process and
everything it starts inherit them unchanged.
"""

from __future__ import annotations

import dataclasses
import os
import shlex
from typing import Mapping, Optional, Sequence

#: The variables QIX_CACHE_DIR / --cache-dir fills, and the subdirectory each gets.
CACHE_ENV = (
    ("TND_STARTUP_CACHE_DIR", "startup"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TND_CUDA_HOME_CACHE", "cuda-home"),
)

_DEDICATED = (
    ("model", "--model", "QIX_MODEL", ""),
    ("host", "--host", "QIX_HOST", "127.0.0.1"),
    ("port", "--port", "QIX_PORT", "8000"),
)


@dataclasses.dataclass
class Setting:
    name: str    # model | host | port | cache-dir | api-key | extra args
    value: str   # "" when unset
    source: str  # flag | env QIX_ARGS | env QIX_<NAME> | default


@dataclasses.dataclass
class Resolved:
    argv: list            # the tnd.serve argv to parse, without --cache-dir
    table: list           # Setting rows: model, host, port, cache-dir, api-key, extra args
    cache_dir: str = ""   # resolved; never empty once resolve() succeeds
    # The variables to set on every process started: QIX_CACHE_DIR (always, the resolved value)
    # and the cache variables the environment leaves unset.
    env: dict = dataclasses.field(default_factory=dict)
    error: str = ""       # non-empty: refuse the launch
    # --api-key / QIX_API_KEY, resolved; "" when none. Never printed; ``argv`` holds no --api-key.
    api_key: str = ""


#: The variable every process reads the static API key from (csrc/server/static_key_rules.h).
API_KEY_ENV = "QIX_API_KEY"
#: The longest key accepted (csrc/server/static_key_rules.h kApiKeyMaxBytes). A security bound,
#: not a tuning value: it keeps the header under cpp-httplib's 8 KiB line limit.
API_KEY_MAX_BYTES = 4096

# The words of the C++ kApiKeyEnvEmpty (static_key_rules.h).
API_KEY_ENV_EMPTY = "QIX_API_KEY is set but empty: put the key in it, or unset it to serve with no key"

# The secret-bearing flags taken off a command line by their exact name only
# (kGuardedFlags in static_key_rules.h). tnd.serve's argparse also takes a unique prefix, so
# a shortened one is refused instead.
GUARDED_FLAGS = ("--api-key", "--ssl-certfile", "--ssl-keyfile")


def abbreviated_guarded_flag(argv: Sequence[str]) -> str:
    """The first token of ``argv`` that is a shortened form of a guarded flag (a strict prefix
    at least four characters long, alone or before ``=``), else ``""``. Only the flag part is
    returned, never a value. The C++ twin is ``abbreviated_guarded_flag``."""
    for tok in argv:
        if not tok.startswith("--"):
            continue
        name = tok.split("=", 1)[0]
        if len(name) < 4:
            continue
        for flag in GUARDED_FLAGS:
            if len(name) < len(flag) and flag.startswith(name):
                return name
    return ""


def abbreviated_guarded_flag_problem(name: str) -> str:
    for flag in GUARDED_FLAGS:
        if len(name) < len(flag) and flag.startswith(name):
            return (f"{name} is short for {flag}: write {flag} in full (tnd-serve finds and "
                    "moves this flag only by its full name)")
    return ""


def api_key_problem(key: str) -> str:
    """Empty when ``key`` can be a key, else why not, in the words of the C++ servers
    (``static_key_problem``). The reason never quotes the key."""
    if not key:
        return "is empty"
    raw = key.encode("utf-8", "surrogateescape")
    if len(raw) > API_KEY_MAX_BYTES:
        return f"is longer than {API_KEY_MAX_BYTES} bytes"
    if any(b < 0x21 or b > 0x7E for b in raw):
        return "holds a space, a control byte or a byte outside printable ASCII"
    # cpp-httplib percent-decodes the Authorization header, so a key with '%' matches no client.
    if "%" in key:
        return ("holds '%': the HTTP server percent-decodes the Authorization header, so no client "
                "could send this key back unchanged")
    return ""


def join_hiding_api_key(argv: Sequence[str]) -> str:
    """``argv`` joined by spaces, every --api-key value shown as ``<set>``: the form a log line
    may show."""
    out, i, toks = [], 0, list(argv)
    while i < len(toks):
        t = toks[i]
        if t.startswith("--api-key="):
            out.append("--api-key=<set>")
        elif t == "--api-key" and i + 1 < len(toks):
            out += [t, "<set>"]
            i += 1
        else:
            out.append(t)
        i += 1
    return " ".join(out)


def without_api_key(argv: Sequence[str]) -> list:
    """``argv`` with every ``--api-key V`` / ``--api-key=V`` removed."""
    return _without(argv, "--api-key")


def _last_value(argv: Sequence[str], flag: str) -> Optional[str]:
    out = None
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            out = argv[i + 1]
        elif tok.startswith(flag + "="):
            out = tok[len(flag) + 1:]
    return out


def _without(argv: Sequence[str], flag: str) -> list:
    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == flag:
            skip = True
            continue
        if tok.startswith(flag + "="):
            continue
        out.append(tok)
    return out


def _valid_port(s: str) -> bool:
    # ASCII digits only, as in the C++ resolver (str.isdigit would take other Unicode digits).
    return s.isascii() and s.isdigit() and 1 <= int(s) <= 65535


def default_cache_dir(env: Mapping[str, str]) -> str:
    """``${XDG_CACHE_HOME:-$HOME/.cache}/qix`` (the passwd home when HOME is unset)."""
    if env.get("XDG_CACHE_HOME"):
        return f"{env['XDG_CACHE_HOME']}/qix"
    home = env.get("HOME")
    if not home:
        try:
            import pwd
            home = pwd.getpwuid(os.getuid()).pw_dir
        except (ImportError, KeyError):
            home = "/root"
    return f"{home}/.cache/qix"


def resolve(argv: Sequence[str], env: Mapping[str, str]) -> Resolved:
    """The argv and the settings table for this launch. Pure: reads ``env``, writes nothing."""
    argv = list(argv)
    extra: list = []
    raw = env.get("QIX_ARGS") or ""
    if raw:
        try:
            extra = shlex.split(raw)
        except ValueError as exc:
            return Resolved(argv=argv, table=[], error=f"QIX_ARGS cannot be split: {exc}")
    for toks in (extra, argv):
        ab = abbreviated_guarded_flag(toks)
        if ab:
            return Resolved(argv=argv, table=[], error=abbreviated_guarded_flag_problem(ab))
    table, from_vars = [], []
    for name, flag, var, fallback in _DEDICATED:
        v = _last_value(argv, flag)
        w = _last_value(extra, flag)
        e = env.get(var) or ""
        if v is not None:
            table.append(Setting(name, v, "flag"))
        elif w is not None:
            table.append(Setting(name, w, "env QIX_ARGS"))
        elif e:
            if flag == "--port" and not _valid_port(e):
                return Resolved(argv=argv, table=[],
                                error=f"{var} must be a port number from 1 to 65535 (got '{e}')")
            table.append(Setting(name, e, f"env {var}"))
            from_vars += [flag, e]
        else:
            table.append(Setting(name, fallback, "default"))
    v, w, e = _last_value(argv, "--cache-dir"), _last_value(extra, "--cache-dir"), env.get("QIX_CACHE_DIR") or ""
    if v is not None:
        cache = Setting("cache-dir", v, "flag")
    elif w is not None:
        cache = Setting("cache-dir", w, "env QIX_ARGS")
    elif e:
        cache = Setting("cache-dir", e, "env QIX_CACHE_DIR")
    else:
        cache = Setting("cache-dir", default_cache_dir(env), "default")
    table.append(cache)
    cache_env = {var: f"{cache.value}/{sub}" for var, sub in CACHE_ENV if not env.get(var)}
    cache_env["QIX_CACHE_DIR"] = cache.value
    v, w, e = _last_value(argv, "--api-key"), _last_value(extra, "--api-key"), env.get(API_KEY_ENV)
    if v is None and w is None and e == "":
        return Resolved(argv=argv, table=[], error=API_KEY_ENV_EMPTY)
    e = e or ""
    if v is not None:
        api_key, key_source = v, "flag"
    elif w is not None:
        api_key, key_source = w, "env QIX_ARGS"
    elif e:
        api_key, key_source = e, f"env {API_KEY_ENV}"
    else:
        api_key, key_source = "", "default"
    if key_source != "default" and not api_key:
        return Resolved(argv=argv, table=[],
                        error="--api-key is empty: give a key, or leave the flag out to serve with no key")
    table.append(Setting("api-key", "set (value not printed)" if api_key else "", key_source))
    table.append(Setting("extra args", join_hiding_api_key(extra), "env QIX_ARGS") if extra
                 else Setting("extra args", "", "default"))
    return Resolved(argv=from_vars + _without(_without(extra + argv, "--cache-dir"), "--api-key"),
                    table=table, cache_dir=cache.value, env=cache_env, api_key=api_key)


def lines(r: Resolved, env: Mapping[str, str]) -> list:
    """The start-up log lines, the same text ``tnd-serve`` prints. HF_TOKEN's value is never printed."""
    out = []
    for row in r.table:
        value = row.value or "none"
        out.append(f"settings: {row.name} = {value} ({row.source})")
    for var, value in sorted(r.env.items()):
        if var == "QIX_CACHE_DIR":
            continue
        out.append(f"settings: {var} = {value} (from cache-dir)")
    out.append("settings: HF_TOKEN " + ("set (value not printed)" if env.get("HF_TOKEN") else "not set")
               + "; passed through unchanged")
    out.append("settings: HF_HOME = " + (env.get("HF_HOME") or "not set (~/.cache/huggingface)")
               + "; passed through unchanged")
    return out
