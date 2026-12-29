#!/bin/sh
# qix container health check: GET /health on the address the entrypoint wrote. 200 means the server takes
# requests; 503 means it is still loading the model or is draining (docs/user/operations.md).
#
# A server started with --ssl-certfile speaks https only and drops a plain request without an HTTP answer. So a
# plain request that got no HTTP answer is asked again over https. That second request skips the certificate check
# (-k): it asks whether this container's own server answers, not who it is. A plain server that answers, with 200 or
# with an error status such as 503, is judged on that answer alone, as before.
set -eu
host=127.0.0.1
port="${QIX_PORT:-8000}"
listen="${QIX_RUN_DIR:-/tmp}/qix-listen"
if [ -r "$listen" ]; then
    read -r host port < "$listen"
fi
case "$host" in
    *:*) host="[$host]" ;;
esac
rc=0
msg=$(curl -fsS --max-time 4 -o /dev/null "http://$host:$port/health" 2>&1) || rc=$?
[ "$rc" -eq 0 ] && exit 0
# curl exit 22: the server answered over plain HTTP with an error status. That answer is the result.
if [ "$rc" -eq 22 ]; then
    printf '%s\n' "$msg" >&2
    exit "$rc"
fi
exec curl -fsS -k --max-time 4 -o /dev/null "https://$host:$port/health"
