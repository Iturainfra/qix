#!/usr/bin/env -S python3 -I
"""A stand-in for qix-engine in the core's tests: the same flags, stdin key, stdout lines, HTTP
routes, --exit-with-parent and SIGTERM exit. It records what it was given inside the --model folder.
A file named `serve` there makes it report running requests; one named `linger` makes SIGTERM take
two seconds while it keeps serving, as a drain does."""

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = sys.argv[1:]
MODEL = ARGS[ARGS.index("--model") + 1]
TOKENS_PER_SECOND = 100


def record(name, text):
    with open(os.path.join(MODEL, name), "a", encoding="utf-8") as f:
        f.write(text + "\n")


signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
KEY = sys.stdin.readline().rstrip("\n") if "--api-key-stdin" in ARGS else None
record("argv", json.dumps(ARGS))
record("env", json.dumps(dict(os.environ)))
if KEY is not None:
    record("stdin_key", KEY)
record("pids", str(os.getpid()))
# The key on stderr, to check that it does not reach the service's log.
print(f"[fake-engine] my key is {KEY}", file=sys.stderr, flush=True)
# Terminal control characters, which must not reach the log.
print("[fake-engine] colour \x1b[31mred\x07", file=sys.stderr, flush=True)

PARENT = os.getppid()


def follow_parent():
    while os.getppid() == PARENT:
        time.sleep(0.05)
    os._exit(0)


if "--exit-with-parent" in ARGS:
    threading.Thread(target=follow_parent, daemon=True).start()

print(json.dumps({"event": "loading", "progress": 0.4}), flush=True)
time.sleep(0.8)

serving_since = None


def metrics():
    global serving_since
    running = waiting = generated = count = 0
    ttft_sum = 0.0
    if os.path.exists(os.path.join(MODEL, "serve")):
        if serving_since is None:
            serving_since = time.monotonic()
        running, waiting, count, ttft_sum = 2, 1, 2, 0.5
        generated = int((time.monotonic() - serving_since) * TOKENS_PER_SECOND)
    labels = 'engine="0",model_name="/a folder/with spaces"'
    return "".join(
        f"# TYPE {name} untyped\n{name}{{{labels}}} {value}\n"
        for name, value in (
            ("vllm:time_to_first_token_seconds_count", count),
            ("vllm:time_to_first_token_seconds_sum", ttft_sum),
            ("vllm:num_requests_running", running),
            ("vllm:num_requests_waiting", waiting),
            ("vllm:generation_tokens_total", generated),
        )
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Authorization"):
            record("keyed", f"{time.time()} {self.path}")
        port = self.server.server_address[1]
        if self.headers.get("Host") != f"127.0.0.1:{port}" or self.headers.get("Origin"):
            return self.answer(403, "{}")
        if self.path == "/health":
            return self.answer(200, json.dumps({"status": "ok", "model": MODEL}))
        if KEY is not None and self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.answer(401, "{}")
        if self.path == "/metrics":
            return self.answer(200, metrics())
        if self.path == "/tnd/engine_info":
            info = {"model_bytes": 1000, "kv_bytes": 200, "budget_bytes": 5000, "last_error": None}
            return self.answer(200, json.dumps(info))
        return self.answer(404, "{}")

    def answer(self, status, body):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(("127.0.0.1", int(ARGS[ARGS.index("--port") + 1])), Handler)


def leave():
    record("asked_to_stop", str(time.time()))
    if os.path.exists(os.path.join(MODEL, "linger")):
        time.sleep(2)
    server.shutdown()


# SIGTERM from here on: stop serving, note the clean exit, leave with 0.
signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=leave).start())
print(json.dumps({"event": "listening", "host": "127.0.0.1", "port": server.server_address[1]}), flush=True)
print("[fake-engine] listening", file=sys.stderr, flush=True)
server.serve_forever(poll_interval=0.05)
record("drained", str(os.getpid()))
