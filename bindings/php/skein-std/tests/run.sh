#!/bin/sh
# usage: tests/run.sh [filter]    BUILD: a build of ext-buffers, php-skein and the plugins (tools/build.sh, default /tmp/skein-build);
# SKEIN_ONNXRUNTIME_LIBRARY for the onnxruntime tests.
B=${BUILD:-/tmp/skein-build}
export SKEIN_PLUGIN_PATH=${SKEIN_PLUGIN_PATH:-$B/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so}
exec php -n -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$(dirname "$0")/run.php" "$@"
