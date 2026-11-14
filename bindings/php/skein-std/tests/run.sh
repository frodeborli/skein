#!/bin/sh
# usage: tests/run.sh [filter]    BUILD: a build of ext-buffers, php-skein and the plugins (tools/build.sh, default /tmp/skein-build): the
# ggml tests skip without its ggml plugin.
B=${BUILD:-/tmp/skein-build}
export SKEIN_PLUGIN_PATH=${SKEIN_PLUGIN_PATH:-$B/cmake/plugins/ggml/libskein-backend-ggml.so}
exec php -n -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$(dirname "$0")/run.php" "$@"
