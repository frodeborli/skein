#!/bin/sh
# tools/bench-qwen27b.sh <model dir> [build dir] [ks, default "0 1 2 3 4"]
# Reproduces docs/baselines/qwen27b-3090.md: the first token cold (the model's files evicted from the page cache with posix_fadvise, no root needed)
# and warm, plain greedy tok/s, MTP k = 1..4. One process per measurement. BUILD: a tools/build.sh build (ext-buffers, php-skein, the onnxruntime
# plugin built with nvcc); SKEIN_ONNXRUNTIME_LIBRARY and the CUDA libraries as tools/cuda-env.sh sets them.
set -e
M=${1:?model dir}; B=${2:-${BUILD:-/tmp/skein-build}}; KS=${3:-0 1 2 3 4}
here=$(cd "$(dirname "$0")" && pwd)
set -- "${NVIDIA_SITE:-$HOME/vllm-env/lib/python3.12/site-packages}"   # cuda-env.sh reads its directory from $1
. "$here/cuda-env.sh"
export SKEIN_PLUGIN_PATH=${SKEIN_PLUGIN_PATH:-$B/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so}
PHP="php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so"
evict() { python3 -c 'import os,sys
for d,_,fs in os.walk(sys.argv[1]):
    for f in fs:
        fd=os.open(os.path.join(d,f),os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$1"; }
evict "$M"
printf 'cold   '; $PHP "$here/bench-qwen27b.php" "$M" 0 32 || true
for k in $KS; do
  printf 'k=%s    ' "$k"; $PHP "$here/bench-qwen27b.php" "$M" "$k" || true
done
