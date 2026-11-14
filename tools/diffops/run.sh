#!/bin/bash
# usage: tools/diffops/run.sh <build dir> <out dir> [doc]
# The differential op tests: tools/diffops/run.php runs every case on the reference backend, each device of the ggml plugin and pjrt (when
# SKEIN_PJRT_PLUGIN names XLA's plugin; with the CUDA libraries of its venv), tools/diffops/oracle.py checks them against torch (Float64) and
# writes the coverage matrix ([doc], default docs/coverage.md). PYTHON: a Python with torch (default ~/vllm-env/bin/python). Each process runs
# under a memory cap (systemd-run MemoryMax, MEM, default 8G). Exit status: the oracle's (1: a mismatch, a fallback or an unlisted error).
b=$1 out=$2
here=$(cd "$(dirname "$0")/../.." && pwd)
doc=${3:-$here/docs/coverage.md}
PYTHON=${PYTHON:-$HOME/vllm-env/bin/python}
CAP="systemd-run --user --scope -q -p MemoryMax=${MEM:-8G} -p MemorySwapMax=0"
php="php -n -d memory_limit=-1 -d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
rm -rf "$out"; mkdir -p "$out"
export SKEIN_PROFILE=none TF_CPP_MIN_LOG_LEVEL=3 GGML_NO_BACKTRACE=1
dirs=()
ggml=$b/cmake/plugins/ggml/libskein-backend-ggml.so
targets=(reference)
if [ -f "$ggml" ]; then
	targets+=($(SKEIN_PLUGIN_PATH=$ggml $php -r 'echo implode(" ", Skein\backends()["ggml"] ?? []);'))
fi
# (run.php records a case that aborts the process as a crash; it starts again after the cases done)
for i in $(seq 100); do SKEIN_PLUGIN_PATH=$ggml setsid -w timeout -k 10 1800 $CAP $php "$here/tools/diffops/run.php" "$out/ggml" "${targets[@]}" 2>"$out/ggml.err" && break; done
[ -f "$out/ggml/index.json" ] || exit 2
dirs+=("$out/ggml")
pjrt=$b/cmake/plugins/pjrt/libskein-backend-pjrt.so
if [ -f "$SKEIN_PJRT_PLUGIN" ] && [ -f "$pjrt" ]; then
	(unset LD_LIBRARY_PATH; . "$here/tools/cuda-env.sh" "${SKEIN_PJRT_PLUGIN%/jax_plugins/*}" >/dev/null
	 for i in $(seq 100); do SKEIN_PLUGIN_PATH=$pjrt setsid -w timeout -k 10 1800 $CAP $php "$here/tools/diffops/run.php" "$out/pjrt" pjrt 2>"$out/pjrt.err" && break; done)
	[ -f "$out/pjrt/index.json" ] || exit 2
	dirs+=("$out/pjrt")
fi
setsid -w timeout -k 10 1800 $CAP "$PYTHON" "$here/tools/diffops/oracle.py" "${dirs[@]}" --doc "$doc" --json "$out/results.json"
