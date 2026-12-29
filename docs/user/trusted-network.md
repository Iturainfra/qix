# Trusted network: what qix listens on, and what it trusts

qix's open engine has one optional check of its own, a single static API key on the HTTP port
(`--api-key`, below), and optional TLS on that same port (`--ssl-certfile`, below). It has no
per-user sign-in, no authorization, and no encryption on any other socket. Without a key it trusts every process that can reach one of its sockets. This page lists those sockets, says where each
one binds by default, and lists the known exposures. Read it before you open any qix port to a
network you do not control.

Terms used on this page:

- **Rank**: one `python -m tnd.serve` process. It holds one share of the model on its GPU(s).
- **Copy**: one rank (or one lockstep group of ranks) that serves requests on its own. Several
  copies on one host sit behind the node router.
- **Node router**: `tnd-node-router`, the C++ front end that `qix-serve` starts when it runs more
  than one rank on a host. It forwards requests to the copies.
- **Rank 0**: the first rank of a tensor-parallel or expert-parallel group. The other ranks of the
  group connect to it.
- **Port family**: the ports one group of ranks uses, counted from that group's `MASTER_PORT`.
- **Packaged build**: an install made from the licensed `.deb` package (`tensor-native-driver`), with its `tnd-server`
  systemd units and launch scripts. That packaging is not in the open source tree. A passage marked
  "packaged build only" does not apply to a build from source, to a `pip` install, or to the open
  `qix` apt and dnf packages and their `qix` service ([linux-packages.md](linux-packages.md)).

## The short version

- Every HTTP listener binds `127.0.0.1` unless you pass `--host`.
- The rank-to-rank sockets that qix opens bind `MASTER_ADDR`, which defaults to `127.0.0.1`.
- One rank-to-rank socket is opened by torch, not by qix. Torch decides where it listens, on one
  host too (see "Sockets that ignore `MASTER_ADDR`").
- `qix-serve` starts every group of ranks on one host. A group that spans hosts is not part of the
  open engine ([not-included.md](not-included.md)).
- Pass `--api-key` (or set `QIX_API_KEY`) on any HTTP listener that is not on loopback. Every
  route but `/health` then needs `Authorization: Bearer <key>`. Without a key qix does not check
  who sent a request.
- The key is one shared secret, not per-user sign-in. It crosses the network in clear unless
  `--ssl-certfile` / `--ssl-keyfile` (below, "TLS") or a proxy encrypts the connection. For per-user keys, put an authenticating proxy (nginx,
  Envoy) in front, or load an admission identity plugin.
- With `--kv-events-config`, each copy opens one more TCP listener, the KV events socket. It binds
  `127.0.0.1` unless the endpoint names another address. It checks no credential, and every
  subscriber reads the token ids of every announced block (see "KV events socket").

## HTTP: the OpenAI-compatible API

### Where it listens

| Launch path | Default bind | Where the default is set |
|---|---|---|
| `python -m tnd.serve` | `127.0.0.1` | `python/tnd/serve.py` (`--host`, default `127.0.0.1`) |
| `qix-serve` with one rank | `127.0.0.1` | `python/tnd/serve.py`: `qix-serve` runs the rank with the operator's arguments and adds no `--host` (`csrc/serve_auto/tnd_serve_main.cpp`, `exec_single`) |
| `qix-serve` with several ranks | node router on `--host`, default `127.0.0.1` | `csrc/serve_auto/tnd_serve_main.cpp` (`spec.host`) |
| `tnd-node-router` run by hand | `127.0.0.1` | `csrc/distributed/node_router.h` (`NodeRouterConfig::host`) |
| `python -m tnd.router` | `127.0.0.1` | `python/tnd/router.py:358` (`--host`, default `127.0.0.1`) |
| `python -m tnd.dp_router` | `127.0.0.1` | `python/tnd/dp_router.py:600` (`--host`, default `127.0.0.1`) |

When `qix-serve` runs several ranks, each rank's own HTTP port binds `127.0.0.1`
(`csrc/serve_auto/launch.cpp`, `rank_commands`). The rank ports start at `--port` + 10000, or at
`--port` - 10000 when that would pass 65535 (`csrc/serve_auto/launch.cpp`, `plan_ports`). Only the node router listens on the address you chose
(`csrc/serve_auto/launch.cpp`, `router_command`).

`qix-serve` and `tnd-node-router` print one line at start-up when they listen on loopback only
(`csrc/serve_auto/tnd_serve_main.cpp`, `csrc/distributed/node_router_main.cpp`).
That line says how to listen on every interface. A rank or a router that listens beyond loopback
with no API key and no identity plugin prints a line that says anyone who reaches the port can call
every route, and how to set a key.

**Packaged build only.** The systemd unit `tnd-server` reads `TND_HOST` from
`/etc/tnd-server/tnd-server.conf`; the shipped value is `127.0.0.1`. The launch scripts
`tnd-serve-tp-launch` (a tensor-parallel group) and `tnd-serve-copy-launch` also default to
`127.0.0.1`. Each adds its own `--host` only when you passed none, so a `--host` you pass always
wins.

### How to listen on every interface

Pass `--host 0.0.0.0`:

```bash
qix-serve --model <MODEL> --host 0.0.0.0 --port 8000
```

**Packaged build only.** For the systemd unit, set `TND_HOST=0.0.0.0` in
`/etc/tnd-server/tnd-server.conf`.

vLLM listens on every interface by default. qix does not. A script written for vLLM that relies
on that default needs `--host 0.0.0.0` added to reach qix from another host.

### What listening on every interface exposes

With no API key, everything on the listener is open to anyone who can reach the port. With
`--api-key`, every route but `/health` needs the key (see "The API key" below).

A rank's listener has 10 routes, declared in one table (`csrc/server/http_server.cpp`, `kRoutes`).
The last column says whether the route needs the key when one is set:

| Route | Method | What it does | Needs the key |
|---|---|---|---|
| `/v1/chat/completions` | POST | generate | yes |
| `/v1/completions` | POST | generate | yes |
| `/v1/models` | GET | the served model id | yes |
| `/health` | GET | liveness; 503 while the rank drains or sleeps | no |
| `/metrics` | GET | Prometheus text; see [metrics.md](metrics.md) | yes |
| `/tnd/window_stats` | GET | token counters since start (request count, input, cached and output tokens, a prompt-length histogram) | yes |
| `/tnd/reset_prefix_cache` | POST | drops every cached prefix that no request holds | yes |
| `/sleep` | POST | stops serving and frees the rank's GPU memory | yes, then the loopback rule |
| `/wake_up` | POST | restores the memory and serves again | yes, then the loopback rule |
| `/is_sleeping` | GET | the rank's sleep state | yes, then the loopback rule |

The two `/tnd/*` admin routes and `/metrics` share the listener with the API. With no key, none of
them checks who called, and anyone who can reach the port can empty the prefix cache, which makes
the following requests recompute their prompts.

The three sleep routes check one thing: the address of the peer's socket. They answer a peer on
`127.0.0.0/8`, `::1` or `::ffff:127.x.y.z` and refuse any other peer with `403`
(`csrc/server/sleep_control.cpp:25-44`). Two limits of that check:

- It is a peer-address check, not authentication. A reverse proxy on the same host is a loopback
  peer. So the routes also refuse, with `403`, a loopback request that carries a `Forwarded`,
  `X-Forwarded-For` or `X-Real-IP` header: a proxy relayed it (`csrc/server/http_server.cpp`
  `sleep_relay_header`, #1090). nginx adds `X-Forwarded-For` only when its config says so; a
  same-host proxy that forwards `/sleep` without any of these headers still looks like a local
  process, and any client of that proxy can put the rank to sleep. Do not forward the three routes.
- `--sleep-remote` on `tnd.serve` turns both checks off (`python/tnd/serve.py`, `--sleep-remote`).
  Any peer that reaches the port, and any proxy that relays to it, can then sleep and wake the rank.

A sleeping rank answers every inference request with `503`
([operations.md](operations.md#sleep-and-wake)).

On the node router's listener (`csrc/distributed/node_router.cpp`), only five routes exist:
`/v1/chat/completions`, `/v1/completions`, `/health`, `/v1/models` and `/metrics`. They are
declared in one table, `kRouterRoutes` in `csrc/distributed/node_router.cpp`. The router does not
forward `/tnd/*` or the sleep routes. In a multi-rank launch those routes are therefore only on
the rank ports, which bind `127.0.0.1`.

When an admission identity plugin is loaded ([plugins.md](plugins.md)), it sees every request on
all 10 rank routes before the handler runs, and may refuse it. On the sleep routes its check runs
first and the loopback rule runs after it. A loaded identity plugin replaces the API key: the
plugin decides, and the key is not checked. With neither a plugin nor a key, nothing checks the
caller.

### The API key

One static key, the same `--api-key` flag vLLM and SGLang take. Set it with the flag or with the
environment variable `QIX_API_KEY`:

```bash
export QIX_API_KEY="$(openssl rand -base64 32)"
qix-serve --model <MODEL> --host 0.0.0.0 --port 8000
curl -H "Authorization: Bearer $QIX_API_KEY" http://<host>:8000/v1/models
```

- **What it covers.** Every route of the rank and of the node router except `/health`. A request
  without `Authorization: Bearer <key>`, with another scheme (`Basic`), or with a wrong key gets
  `401`, a `WWW-Authenticate: Bearer` header and an OpenAI-shaped error body of type
  `authentication_error`. The handler does not run: a refused inference request takes no queue
  place and reaches no copy. Each refusal posts the `TND_EV_SEC_ADMIT_REJECT` event with the path,
  as a plugin's refusal does.
- **A refused client cannot make the server hold a large body.** A POST without the key whose body
  is over 64 KiB, or is sent chunked, is answered `401` before the body is read, and the
  connection is closed. A smaller body is read and then refused.
- **`/health` stays open,** so a load balancer and the node router's own probe need no credential.
- **`/metrics` needs the key.** A Prometheus scrape needs `authorization: credentials: <key>` (type
  `Bearer`) in its scrape config. vLLM leaves `/metrics` open; qix does not.
- **What a key can be.** 1 to 4096 bytes of printable ASCII with no space and no `%`. An empty key
  (an empty flag, or `QIX_API_KEY` set to the empty string), or one with a space, a tab, a newline,
  another control byte or a `%`, stops the start with a message that does not quote the key. The
  HTTP server percent-decodes every header value before the check reads it, so a key with `%`
  could never match what a client sends. `openssl rand -base64 32` and `openssl rand -hex 32` never
  produce a `%`.
- **Write the flag in full.** `qix-serve` and `tnd.serve` refuse a shortened `--api-key` such as
  `--api`, because only the full name is taken off the children's command lines.
- **Where the key travels.** `qix-serve` takes `--api-key` off every command line it starts and
  hands the key to the ranks and the router in `QIX_API_KEY`, so it is not in their `ps` lines. The
  router passes the client's `Authorization` on to the copies, which hold the same key. No start-up
  line, settings line or request log line prints the key; the settings table says
  `api-key = set (value not printed)`. A flag on `qix-serve`'s own command line is visible in `ps`
  and may land in shell history: the environment variable is the safer way.
- **What it is not.** One shared secret, not per-user sign-in: everyone who holds it has every
  right. There is one key, no rotation without a restart and no audit of who used it. Those, and
  keys per team, are paid identity plugins.
- **It is sent in clear** over plain HTTP. Anyone who can read the traffic reads the key. Turn on
  TLS (next section), or put a TLS proxy in front, on a network you do not control.
- **With an identity plugin loaded** the plugin decides and the key is not checked. Both the rank
  and the router print one start-up line that says so.
- `python -m tnd.router` and `python -m tnd.dp_router`, the Python developer routers, do not check
  the key. `tnd.dp_router` passes the client's `Authorization` on to a rank for the two inference
  routes, so a rank that holds a key admits a client that sends it. Its own `GET /v1/models` asks
  each rank with no `Authorization` (`python/tnd/dp_router.py`, `_models`), so behind ranks that
  hold a key it answers `503` ("no live ranks to serve /v1/models"). Use `tnd-node-router` in
  front of ranks that hold a key.

### TLS

`--ssl-certfile CERT --ssl-keyfile KEY` (vLLM's names) make the public HTTP listener speak https
only. `CERT` is a PEM certificate chain and `KEY` its unencrypted PEM private key.

```bash
export QIX_API_KEY="$(openssl rand -base64 32)"
qix-serve --model <MODEL> --host 0.0.0.0 --ssl-certfile /etc/qix/cert.pem --ssl-keyfile /etc/qix/key.pem
curl --cacert /etc/qix/cert.pem -H "Authorization: Bearer $QIX_API_KEY" https://<host>:8000/v1/models
```

- **What is encrypted:** the public listener only. That is the node router when `qix-serve` starts
  one, or the rank itself when it is the only public listener (one rank, or the one tensor-parallel
  group's rank 0). `qix-serve` gives the two flags to that process and to no other.
- **What is not:** the ranks behind the router listen on 127.0.0.1 in plain HTTP, and the router
  calls them that way. The rank-to-rank sockets (below) carry no TLS.
- **A pair that does not load stops the start**, with OpenSSL's reason (a missing file, a key that
  does not match the certificate, an encrypted key). `tnd.serve` checks the pair before it loads the
  model, so a mistyped path is refused in seconds. A key protected by a passphrase is refused at
  once; qix never asks for a passphrase. qix never falls back to plain HTTP. A plain
  `http://` client on the TLS port gets no answer.
- **Not supported:** client certificates (paid), an encrypted key, reloading the certificate
  without a restart.
- **The build needs OpenSSL 3 or later** (CMake option `TND_HTTP_TLS`, ON when OpenSSL is found). A
  build without it refuses `--ssl-certfile` with exit code 2 before the model loads. The DEB, the
  private engine wheel and the public `iturai-qix` wheel are configured with
  `TND_REQUIRE_HTTP_TLS=ON`, so they cannot ship without TLS; each wheel job also fails a wheel that
  holds no `libssl`. The DEB depends on `libssl3`; the wheel carries its own `libssl.so.3`.
- **Write the flags in full.** `qix-serve` and `tnd.serve` refuse a shortened `--ssl-cert` or
  `--ssl-key`, because `qix-serve` gives these flags to the public listener by their full names.
- **A client that never finishes the handshake** holds a worker for the keep-alive time at most
  (60 s on a rank, 5 s on the router), not for the read timeout, and a stopping server does not
  wait for it.
- **A gone client is noticed under TLS on Linux.** A streaming request whose client closed is let
  go at the next 200 ms client check (`POLLRDHUP`). macOS has no `POLLRDHUP`: there a stream whose
  TLS client closed runs until its next write fails.
- In-tree clients that call the port (`tnd doctor`, the qix smoke client, readiness waits) speak
  plain HTTP on 127.0.0.1; point them at a plain loopback port or use `curl --cacert` by hand.
- **Health checks.** The container image's `HEALTHCHECK` (`deploy/docker/healthcheck.sh`) asks
  `/health` over plain HTTP and, when that gets no HTTP answer, again over https without checking
  the certificate, so it works with TLS on. The Helm chart (`deploy/helm/qix`) and
  `deploy/k8s/qix.yaml` do not: their startup and readiness probes and `helm test` ask `/health`
  over plain HTTP, and neither mounts a certificate. With `--ssl-certfile` in the chart's `args`,
  set `scheme: HTTPS` on both probes' `httpGet` and change the `helm test` URL yourself, or end TLS
  at an ingress in front of a plain-HTTP pod.

### Node router and the identity plugin

`qix-serve` hands the same plugin file to the ranks and to the node router. The router loads the
identity stage of `ADMISSION` from it, and only that stage: quota and capacity stay in the ranks.
With an identity provider loaded:

- The router asks it on all five of its routes before the handler runs. A refusal is answered by
  the router, and the request never reaches a copy.
- On the two inference routes the router calls it twice, before and after it reads the body (the
  second call carries the model), under the router's own request id. `release` comes once per
  request. Its usage carries no token counts: the router does not count tokens. The copy's own
  identity stage sees the request again, under the copy's id, and its `release` carries the counts.
- A proxied request (the two inference routes, and the `/v1/models` and `/metrics` calls the
  router makes on a client's behalf) carries the client's headers to the copy, so the copy's
  identity stage sees the same credential. Hop-by-hop headers, `Host`, `Content-Length`,
  `Content-Type` and `Accept-Encoding` are not passed on. The client's own `Forwarded`,
  `X-Forwarded-For` and `X-Real-IP` are dropped too, and the router sets `X-Forwarded-For` to
  the peer address its socket saw (`end_to_end_headers`), so a provider on the copy can read the
  client address from that header. With no identity provider the router
  passes on `Authorization`, `Accept`, `x-session-id` and the deadline header only, as before.

**The router's health probe carries no credential.** Every `--health-interval` seconds the router
sends `GET /health` to each copy, with no client behind it. The plugin ABI
(`include/tnd/plugin/admission.h`) gives the router no credential of its own for such internal
calls. An identity provider in the ranks must therefore admit `TND_ROUTE_HEALTH` from the router's
peer address, which is loopback when `qix-serve` started the copies. A provider that refuses it
makes every copy read DOWN, and the router answers 503 until the probe passes.

## KV events socket

A KV-aware router (llm-d, Dynamo) learns which prompt prefixes a copy caches from KV events
([openai-server.md](openai-server.md), "KV events for routers"). The listener exists only when
`--kv-events-config` turns events on. It speaks the ZeroMQ PUB protocol over TCP; a router
connects to it and subscribes.

| Listener | Default bind | Port | What it carries | Source |
|---|---|---|---|---|
| KV events publisher, one per copy | `127.0.0.1`; `tcp://*:<port>` binds every interface | `5557` for copy 0; copy N binds the port + N | the hash and the token ids of every announced block, a removal per evicted hash, the session id a request named | defaults at `csrc/server/kv_events.h:66-67`, bind in `KvEventPublisher::KvEventPublisher` (`csrc/server/kv_events.cpp`), per-copy port in `offset_kv_events_endpoint` |

- **No authentication and no encryption.** Any peer that reaches the port can subscribe. The
  ZeroMQ mechanism is NULL: no CURVE, no PLAIN.
- **No HTTP check covers it.** It is a separate TCP listener. An API key, an authenticating proxy
  in front of the HTTP port, or an admission identity plugin does not see a subscriber.
- **It carries token ids.** A subscriber can rebuild the prompt prefix of every announced block.
  Two rules limit what is announced:
  - A request with a cache key (a tenant key or a `cache_salt`) is never announced
    (`csrc/core/scheduler_core.cpp`, the `kv_events_on()` test in the block announcement).
  - The server refuses to start with events on and an admission identity provider loaded
    (`csrc/server/http_server.cpp`, the `kv_events_on()` test at start).
- **Bounded per peer.** At most `max_connections` (16) open connections. A connection that sends no
  ZMTP handshake within 5 s is closed. A connection with more than 16 subscriptions is closed. A
  subscriber that does not read holds at most `hwm` messages and `max_queue_bytes` bytes.

Keep the default loopback bind, or put the socket on a network that only the router can reach.

## Rank-to-rank sockets

A group of ranks (tensor parallel or expert parallel) talks over TCP. Rank 0 opens the listeners;
the other ranks connect to `MASTER_ADDR`. Four listeners take their port from `MASTER_PORT`
(default 29500):

| Listener | Port | Override | Source |
|---|---|---|---|
| expert-parallel NCCL bootstrap | `MASTER_PORT` + 1 (default 29501) | `TND_EP_BOOTSTRAP_PORT` | `csrc/distributed/ep_nccl.cpp:68-83`, bind at `csrc/distributed/rank_id_rendezvous.cpp:93` |
| expert-parallel convoy coordinator | `MASTER_PORT` + 2 (default 29502) | `TND_EP_CONVOY_PORT` | `csrc/distributed/convoy_coordinator.cpp:230-242`, bind at `csrc/distributed/convoy_coordinator.cpp:254` |
| tensor-parallel NCCL bootstrap | `MASTER_PORT` + 3 (default 29503) | `TND_TP_NCCL_PORT` | `csrc/distributed/tp_nccl.cpp:54-64`, bind at `csrc/distributed/rank_id_rendezvous.cpp:93` |
| tensor-parallel batch channel | `MASTER_PORT` + 4 (default 29504) | `TND_TP_BATCH_PORT` | `csrc/distributed/tp_batch_channel.cpp:442-454`, bind at `csrc/distributed/tp_batch_channel.cpp:466` |

These sockets carry no authentication and no encryption.

### Port families

`qix-serve` gives each expert-parallel group, or each copy, its own `MASTER_PORT`. The families
are 10 ports apart (`csrc/serve_auto/launch.cpp:236-246`): the first is the base port, the second
is base + 10, and so on. The base is `TND_SERVE_MASTER_PORT`, else `MASTER_PORT`, else 29500
(`csrc/serve_auto/launch.cpp`, `plan_ports`; another base is chosen when 29500 would share a port
with `--port` or a rank port, and `qix-serve` prints it). With the default base, the first family's ports
are 29501 to 29504 and the second family's are 29511 to 29514. An expert-parallel group listens on
+1, +2 and the torch-owned +3 (below). A tensor-parallel group listens on +3 and +4.

An override such as `TND_EP_BOOTSTRAP_PORT` is one port number. Every rank that inherits it uses
that port, whatever its family.

### Which address they bind

All four call `bind_rank_listener` (`csrc/distributed/rank_bind.h:219`). It binds the address the
other ranks dial:

- `MASTER_ADDR` unset or empty: `127.0.0.1`.
- `MASTER_ADDR=0.0.0.0`: every interface. You asked for it by name.
- a numeric IPv4 address: that address.
- a host name: one IPv4 address of that name. A loopback name takes its first address; any other
  name takes its numerically lowest non-loopback address, so every rank picks the same one. When
  the name has more than one such address, rank 0 prints the one it bound.

Two cases stop start-up instead of opening a socket you did not ask for:

- `MASTER_ADDR` does not resolve. The bind fails, the log line names `MASTER_ADDR`, and the rank
  exits (`csrc/distributed/rank_bind.h:227-236`).
- A name that is not a loopback name resolves only to loopback addresses (for example a host name
  mapped to `127.0.1.1` in `/etc/hosts`). The bind fails the same way.

One case falls back to every interface, and prints a line that says so:

- the bind returns `EADDRNOTAVAIL`, which means `MASTER_ADDR` is not an address of this host. This
  happens with a cloud public address that NAT maps onto a private interface. Rank 0 then listens
  on `0.0.0.0` (`csrc/distributed/rank_bind.h:247-258`).

When `qix-serve` starts an expert-parallel group on one host, it sets `MASTER_ADDR=127.0.0.1` for
each rank (`csrc/serve_auto/launch.cpp:257`). The four listeners above then stay on loopback. The
torch-owned socket below does not follow that setting.

### Sockets that ignore `MASTER_ADDR`

Some sockets are opened by torch, gloo and NCCL, not by qix. qix gives them an address to dial,
not an address to bind. The binding rules below are those libraries' own. Nobody has checked them
with `ss` on a running node, so treat them as unmeasured.

| Socket | Opened by | What it binds |
|---|---|---|
| torch's TCPStore | `torch.distributed.init_process_group` on rank 0, when the expert-parallel exchange starts its gloo group with `init_method="tcp://MASTER_ADDR:PORT"` (`python/tnd/_ep_runner.py:697-700`); the NCCL group of the DeepEP exchange does the same (`python/tnd/_ep_runner.py:716-719`) | port `MASTER_PORT` + 3 (`TND_EP_A2A_PORT` overrides), on the address torch chooses. Torch's store server takes a port, not an address, so expect every interface. `MASTER_ADDR` is only the address the peers dial. |
| gloo data sockets | the gloo process group | one listener per rank on a port the kernel picks, on the interface gloo chooses (`GLOO_SOCKET_IFNAME` selects it) |
| NCCL data sockets | NCCL, for its own bootstrap ring and its socket transport | ports the kernel picks, on the interface NCCL chooses (`NCCL_SOCKET_IFNAME` selects it) |

So an expert-parallel group on one host, with `MASTER_ADDR=127.0.0.1`, still has the TCPStore on
`MASTER_PORT` + 3 outside qix's bind rule, and gloo and NCCL may listen on an interface that is
not loopback. A firewall, or a host with no untrusted neighbour, is what keeps them private. qix
cannot bind them to loopback from its own code.

### A shared default port

`MASTER_PORT` + 3 is the default of two listeners:

- the tensor-parallel NCCL bootstrap (`csrc/distributed/tp_nccl.cpp:54-64`, override
  `TND_TP_NCCL_PORT`);
- the expert-parallel exchange group's TCPStore (`python/tnd/_ep_runner.py:651-652`,
  `python/tnd/_ep_runner.py:698`, override `TND_EP_A2A_PORT`).

`qix-serve` separates expert-parallel groups by port family, so two groups do not meet. A process
that runs tensor parallelism and expert parallelism in one family (`TND_MOE_EP_HYBRID=1`) has both
on `MASTER_PORT` + 3. Set one of the two overrides there. Whether the two listeners are ever open
at the same moment is not measured.

### The channel hook

qix has a plugin hook on the four listeners in the table above, and on the connections to them.
After each `connect` and each `accept`, and before the first byte, the rank calls the loaded
channel-security plugin (`csrc/distributed/channel_hook.h`; call sites at
`csrc/distributed/rank_id_rendezvous.cpp:146`, `:197`, `csrc/distributed/convoy_coordinator.cpp:388`,
`:576`, `csrc/distributed/tp_batch_channel.cpp:689`, `:793`). The plugin may refuse the connection.
The open engine ships no such plugin: with none loaded, the sockets stay plain and the hook costs
one branch per connection ([plugins.md](plugins.md)).

### The expert-parallel bootstrap exchange

The expert-parallel exchange swaps memory handles once, at start-up, over the torch-owned gloo
group above. qix does not own that socket, so the channel hook is not called on it and no
TND-side check can run on it (`include/tnd/plugin/channel_security.h:31-33`).

## Known exposures

Each item is how the code behaves today. None of them is a bug in a trusted network. Each one
matters when an untrusted party can reach the socket or send requests.

1. **The tensor-parallel batch frame is plain text.** Rank 0 sends every step to the other ranks
   over the batch channel. Each admitted request in that frame carries its prompt tokens and its
   prefix-cache key (`extra_key_lo`, `extra_key_hi`) in clear
   (`csrc/distributed/tp_batch_channel.cpp:257`, `csrc/distributed/tp_batch_channel.cpp:261-262`).
   Anyone who can read the traffic between ranks reads the prompts and the cache keys.
2. **`qix-serve` fetches `config.json` over the network.** When the model's `config.json` is not
   in the local Hugging Face cache, `qix-serve` runs `curl` against `HF_ENDPOINT` (default
   `https://huggingface.co`) to fetch it (`csrc/serve_auto/model_config.cpp:129-138`). An `HF_TOKEN`,
   when set, goes in the `Authorization` header. The offline switch stops the fetch
   (`csrc/serve_auto/model_config.cpp:133`); `qix-serve` then reads only the local cache. See
   "Offline: no outbound call" below.
3. **A client can turn off the end-of-sequence stop.** The request body may set `ignore_eos` and
   `min_tokens` (`csrc/server/openai_schema.h:24`, `csrc/server/openai_schema.h:27`; parsed at
   `csrc/server/openai_schema.cpp:84-86` and `csrc/server/openai_schema.cpp:92`). With `ignore_eos`
   set, the request keeps generating past the model's end token, up to its `max_tokens`. With
   `min_tokens` set, the end token cannot finish the request until it has produced `min_tokens`
   output tokens (`csrc/server/serve_loop.cpp:2260-2261`, `csrc/server/serve_loop.cpp:3284-3285`); after that
   the end token stops it as usual. Either way the request holds a batch row and its KV blocks for
   longer than the model would choose. A proxy in front of qix can strip these two fields.
4. **A loopback peer can put a rank to sleep.** `POST /sleep` needs no credential, only a loopback
   peer address and no proxy header (above). Any local process, and any same-host proxy that
   forwards the route without `Forwarded`, `X-Forwarded-For` or `X-Real-IP`, can stop a rank from
   serving until `POST /wake_up`.
5. **A KV events subscriber reads announced prompt tokens.** With `--kv-events-config` on, any
   peer that reaches the KV events port reads the token ids of every block the copy announces,
   with no credential (see "KV events socket").

## Offline: no outbound call

By default the engine may call the model hub: to fetch a model that is not on disk, its
`config.json` and its tokenizer files. One switch stops every such call. It has three spellings.
They differ in one thing: only `--offline` also stops FlashInfer's own kernel-file download (below).

- `--offline` on `qix-serve` or `python -m tnd.serve`;
- `HF_HUB_OFFLINE=1` in the environment (the variable vLLM and SGLang also obey);
- `TRANSFORMERS_OFFLINE=1`, its older spelling.

A variable is on when its value is `1`, `true`, `yes` or `on`, in any letter case. `qix-serve`,
the Python server and the Hugging Face libraries all read it that way
(`csrc/serve_auto/model_config.cpp` `env_true`, `python/tnd/offline.py` `is_offline`).

Either variable on is the switch, whatever the other one says. `huggingface_hub` alone reads the
pair differently: a set `HF_HUB_OFFLINE` hides `TRANSFORMERS_OFFLINE`, so `HF_HUB_OFFLINE=0` with
`TRANSFORMERS_OFFLINE=1` leaves it online. The engine does not leave that to the library. When the
switch is on in any spelling, `qix-serve` and `python -m tnd.serve` rewrite both variables to `1`
(and set `HF_HUB_DISABLE_TELEMETRY=1`) for the process and for every rank and router it starts,
and flip the copy the libraries took at import (`python/tnd/offline.py` `apply`,
`csrc/serve_auto/model_config.cpp` `apply_offline_flag`). A library caller (`tnd.LLM`) gets the
same rewrite at the weight loader's first hub step.

What the switch covers:

| Outbound call | With the switch on | Code |
|---|---|---|
| `qix-serve`'s `curl` fetch of `config.json` | Not run. The hub cache is read. | `csrc/serve_auto/model_config.cpp:133` |
| Weight and checkpoint download (`snapshot_download`) | Not called. The cached snapshot folder is read off disk. | `python/tnd/model_loader.py` (`_offline_model_path`) |
| Tokenizer and config files for the HTTP server | Not called. The cached snapshot folder is read off disk. | `python/tnd/serve.py` (`_serve_tnd`) |
| `config.json` read before torch loads | Cache only (`local_files_only`). | `python/tnd/serve.py` (`_read_config_json`) |
| `transformers` loaders (`AutoConfig`, `AutoTokenizer`, `GenerationConfig`, the `.bin` fallback) | Cache only: the libraries obey the same two variables. | `python/tnd/tokenizer.py`, `python/tnd/model_loader.py`, `python/tnd/generation_config.py` |
| The Hugging Face usage ping | Off. | `python/tnd/offline.py` |
| The start-up install of FlashInfer's prebuilt kernels (`pip install flashinfer-python` from the package index and `flashinfer-jit-cache` from `https://flashinfer.ai/whl/`), which a start runs when the host has a GPU and FlashInfer but neither the prebuilt kernels nor a compiler | Not run, and no command is started. The log says the kernels were not installed, and the start then stops at the kernel check with the commands to run. Install them before the host goes offline. | `python/tnd/flashinfer_toolchain.py` (`fetch_prebuilt`) |
| Checkpoint size lookups of `qix doctor` and the benchmark harness | Cache only: they call `huggingface_hub`, which obeys the same two variables, and report that the size is unknown. | `python/qix_doctor.py`, `python/tnd/harness/sizing.py` |

The engine itself sends no telemetry and makes no version check, with the switch on or off. The
table above is every outbound call the engine starts on its own; the kernel install is the only
one that is not a model hub call.

With the switch on, a file that is not on the machine stops the start at once, with an error that
names the file. Nothing is retried:

```text
OfflineFileMissing: /srv/hf/hub/models--org--name/snapshots/<commit of main>/config.json: the
config.json of 'org/name' at revision main is not on this machine, and the offline switch is on
(--offline, or HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1), so it was not fetched.
```

The start-up report says what the process may call. `qix-serve` prints
`settings: offline = on ...`, and each serving process logs one `auto-config: loading` line and
puts the same facts under `loading` in the `auto-config: resolved` JSON:

```text
auto-config: loading offline=on outbound=none model files: 5 json, 12 safetensors; weight files read: 12 safetensors; pickle weights refused; trust-remote-code off
```

`model files` counts what sits in the model folder. `weight files read` counts the weight files
the loader opened, by format; the JSON lists each one by path under `weight_files_read`, and the
loader logs one `loading: weight files read: ...` line with every name when the load ends. Config
and tokenizer files are JSON or text read by the Hugging Face libraries and are not listed one by
one.

`outbound` is empty with `--offline`, with one exception described below (a FlashInfer older than
0.6.8). With `HF_HUB_OFFLINE=1` alone it can still name FlashInfer's kernel-file host. With the switch off, it names the model hub (`HF_ENDPOINT`, default
`https://huggingface.co`) unless the model is a local directory, the package index and
FlashInfer's wheel index when this process installed the prebuilt kernels from them, and
FlashInfer's kernel-file host when `flashinfer-cubin` is not installed or is another release.

How it is tested: `scripts/offline_netns_check.py` runs `qix-serve`'s config read, the start of
`python -m tnd.serve` and the offline tests inside a network namespace with no route out, under
`strace`, and fails on one connection attempt. On a machine with no GPU the start is
counted up to the point where a GPU is needed. On a GPU host,
`python3 scripts/offline_netns_check.py --build-dir build --model <folder> --expect-answer` also
requires one answered completion.

What the switch does not cover:

- It is not a security mechanism. It is the plain offline mode other engines have. It does not
  stop a plugin, or a library you added, from calling out. Use a firewall or a network namespace
  with no route out when the host must be unable to reach the internet.
- Addresses you configure are not outbound calls of the engine's choosing and stay as they are:
  the rank-to-rank sockets above, the router's back ends, a plugin's own calls.
- FlashInfer downloads its `trtllm-gen` kernel files at first use when the `flashinfer-cubin`
  package is not installed or is another release than `flashinfer-python`. That download is made
  inside FlashInfer, from
  `https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local`
  (or `FLASHINFER_CUBINS_REPOSITORY`).
  - `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` alone does not stop it. The start-up report lists
    the host under `outbound` and logs a warning.
  - `--offline` stops it: it sets FlashInfer's own `FLASHINFER_NO_DOWNLOAD=1`. FlashInfer 0.6.8 and
    later then raises an error that names the missing file. An older FlashInfer ignores it, and the
    report still lists the host.
  - Before you use `--offline` on a Blackwell GPU, start the server once without it and send one
    request, so the files are on disk. When `flashinfer-cubin` is installed, FlashInfer stores them in that
    package's folder, so this start needs write access there. Without them DeepSeek-V4 can fail at every request. Install
    `flashinfer-cubin` only when it is the same release as `flashinfer-python`: the newest
    `flashinfer-cubin` is 0.6.13, and FlashInfer refuses one of another release.
  - This was read from FlashInfer's source; it has not been run on a GPU node.

## File formats that can run code

A pickle file can run code when it is loaded. `pytorch_model*.bin`, `*.pt`, `*.pth`, `*.ckpt` and
`*.pkl` are pickle files. The engine reads safetensors, JSON and text by default and refuses a
pickle weight file, naming the file and the flag (`python/tnd/load_policy.py`). `qix-serve` and
`python -m tnd.serve` print the refusal as one line with no Python traceback, and exit with a
non-zero status:

```text
error: /models/old/pytorch_model.bin: this is a pickle file, a format that can run code when it
is loaded, so it was not read. qix reads safetensors by default. Convert the checkpoint to
safetensors, or, if you trust the file, pass --allow-pickle-weights (or set
TND_ALLOW_PICKLE_WEIGHTS=1) to read it.
```

`python -m tnd.serve` exits with status 1. Under `qix-serve` the line carries the rank's name in
front (`[rank0] error: ...`) and is followed by `qix-serve`'s own line saying that the rank exited
with status 1. `qix-serve` itself then exits with its own status for a process that died, 9, not
1. A library caller (`tnd.LLM`, `tnd.Embedder`) gets the same text as an `UnsafeFormatRefused`
exception.

With the flag, a model folder whose weights are `pytorch_model.bin`, or
`pytorch_model-0000x-of-0000y.bin` shards with their `pytorch_model.bin.index.json`, loads the same
way a safetensors folder does:

- Each file is read as tensors only (`torch.load(..., weights_only=True)`), which cannot run
  code. A checkpoint that transformers saved holds only tensors, so it loads.
- The flag allows the file format. It does not allow code from the file. A file that cannot be
  read as tensors only is refused in one line that names it, and is not loaded. Such a file is
  damaged, is in torch's old file format from before version 1.6, or needs to run code to load.
  No flag reads such a file today.
- `pytorch_model.bin` is taken when it is there. Otherwise the index names the files, and it may
  name only `pytorch_model*.bin` files in the same folder.
- A name saved without the `model.` prefix (a checkpoint saved from the base model) gets the
  prefix. If any parameter of the model still gets no tensor, the load stops and names it. It does
  not serve zeros in its place. A parameter that the model keeps at zero on purpose, such as
  the attention bias of a Mistral model, is not counted.
- A quantized checkpoint (compressed-tensors pack-quantized, or block FP8) is read from
  safetensors only. As `pytorch_model*.bin` it is refused by name.
- The files are read one at a time, and each is released before the next. On a GPU the tensors
  are mapped from the file instead of copied to host memory first.
- The `accelerate` package is not needed.
- Other pickle names (`*.pt`, `*.pth`, `*.ckpt`, `*.pkl`) are not read as model weights, with or
  without the flag.

| Format | Default | To allow |
|---|---|---|
| safetensors, JSON, text, tokenizer files | Read | |
| Pickle weights (`pytorch_model*.bin` and the like) | Refused by name | `--allow-pickle-weights`, or `TND_ALLOW_PICKLE_WEIGHTS=1` |
| Python files in a model folder (custom model or tokenizer code) | Not run, and not downloaded | `--trust-remote-code` |
| The embedding projection file (`PoolingConfig.projection_path`) | Read as tensors only (`torch.load(..., weights_only=True)`); a file that names any other object is refused | none |

Every model in [supported-models.md](supported-models.md) ships safetensors, so none of them
needs either flag. The `auto-config: loading` line above reports the count of files of each
format in the model folder and the state of both flags.

`scripts/check_unsafe_load.py` fails when engine code under `python/`, `plugins/` or
`integrations/` gains a `pickle.load`, a `torch.load` without `weights_only=True`, or another read
of such a format.

## What to do

- Keep the ranks of one group on one host. `qix-serve` does this.
- Leave `MASTER_ADDR` at its default.
- Firewall the rank ports from everything but the host itself: ports +1 to +4 of every port family
  in use (29501 to 29504 for the first group at the default base, 29511 to 29514 for the second),
  any port you set with an override, and the ephemeral ports gloo and NCCL use.
- Keep the HTTP listener on `127.0.0.1` and put an authenticating proxy in front of it. If the
  proxy runs on another host, listen on a private address, not `0.0.0.0`. If clients reach qix
  directly, set `QIX_API_KEY`, and encrypt the connection.
- Do not forward `/tnd/*`, `/metrics`, `/sleep`, `/wake_up` or `/is_sleeping` through a proxy that
  outside clients reach. A proxy on the same host is a loopback peer. The sleep routes refuse it
  only when it adds `Forwarded`, `X-Forwarded-For` or `X-Real-IP`, so do not rely on that check.
  If a same-host proxy must reach the sleep routes on purpose, start the rank with
  `--sleep-remote`. Scrape `/metrics` from inside the private network.
- Do not pass `--sleep-remote` on a rank whose port an untrusted host can reach.
- Pass `--offline` on hosts that must not reach the internet, after the model is in the local cache
  and one online start and one request have put FlashInfer's kernel files on disk. `HF_HUB_OFFLINE=1` alone leaves
  FlashInfer's own download on.
- Do not pass `--allow-pickle-weights` or `--trust-remote-code` for a model whose files you did
  not make or check yourself.

Apart from the one static API key, the open engine carries no auth mechanism of its own: it has
hooks, and the proxy or a plugin holds the policy.
