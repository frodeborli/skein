#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# skein_batch.sh <build> <out.peak> <args of skein_batch.php...>: as skein_gguf.sh
B=$1; P=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
"$here/../frozen-check.sh" "${SKEIN_STD:-$here/../../../bindings/php/skein-std}" "$here" || exit 1
export SKEIN_PROFILE=${SKEIN_PROFILE-none} SKEIN_PLUGIN_PATH=${SKEIN_PLUGIN_PATH:-$B/cmake/plugins/ggml/libskein-backend-ggml.so}
exec "$here/vram.sh" "$P" php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$here/skein_batch.php" "$@"
