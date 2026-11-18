#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tests/run.sh [filter]    BUILD: a build of ext-buffers, php-skein and the plugins (tools/build.sh, default /tmp/skein-build): the
# ggml tests skip without its ggml plugin.
B=${BUILD:-/tmp/skein-build}
export SKEIN_PLUGIN_PATH=${SKEIN_PLUGIN_PATH:-$B/cmake/plugins/ggml/libskein-backend-ggml.so}
exts=
for e in intl mbstring; do php -n -m | grep -qx "$e" || exts="$exts -d extension=$e"; done   # (shared at home; compiled in elsewhere, Homebrew's PHP: loading them again warns at every start)
exec php -n $exts -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$(dirname "$0")/run.php" "$@"
