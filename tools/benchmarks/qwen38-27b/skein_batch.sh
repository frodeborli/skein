#!/bin/bash
# skein_batch.sh <build> <out.peak> <args of skein_batch.php...>: as skein_gguf.sh
B=$1; P=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
export SKEIN_PROFILE=${SKEIN_PROFILE-none} SKEIN_PLUGIN_PATH=$B/cmake/plugins/ggml/libskein-backend-ggml.so:$B/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so
if [ "$2" = ort ]; then . "$here/../../cuda-env.sh" "${NVIDIA_SITE:-$HOME/vllm-env/lib/python3.12/site-packages}" >/dev/null 2>&1; fi
exec "$here/vram.sh" "$P" php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$here/skein_batch.php" "$@"
