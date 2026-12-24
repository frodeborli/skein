#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# llama-server.sh <llama-server binary> <model.gguf> <benchmark name> <out.jsonl> [llama-server args...]: starts a llama-server on a free port (3 s of
# polling /health), runs bench.py against it (the same harness as every server), stops it. The caller wraps this in the machine's GPU guard
# (3090: flock + systemd-run + numactl; black: ~/skein-rpc/run-guarded.sh). Prints the server's version and its command line on stderr.
bin=$1 model=$2 name=$3 out=$4; shift 4
port=${PORT:-18080}; here=$(cd "$(dirname "$0")" && pwd)
"$bin" --version 2>&1 | grep -iE "version|build" | head -2 >&2
"$bin" -m "$model" --alias bench --host 127.0.0.1 --port $port --jinja --no-webui "$@" > "$out.server.log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null' EXIT
for i in $(seq 600); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; kill -0 $pid 2>/dev/null || { echo "llama-server died: $(tail -5 "$out.server.log")" >&2; exit 1; }; sleep 2; done
curl -sf http://127.0.0.1:$port/props | head -c 1200 > "$out.props.json"
python3 "$here/bench.py" http://127.0.0.1:$port bench "$name" > "$out" 2> "$out.err"
