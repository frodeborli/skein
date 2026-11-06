#!/bin/sh
# usage: tools/run-phpt-ggml.sh <php binary> <build dir> [run-tests.php flags]
# The phpt tests of php-skein's ggml part (bindings/php/tests/ggml) with the ggml plugin loaded (a build with -DSKEIN_PLUGIN_GGML=ON); they skip without it.
php=$1 b=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)
export SKEIN_PLUGIN_PATH=$b/cmake/plugins/ggml/libskein-backend-ggml.so
[ -f "$b/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so" ] && SKEIN_PLUGIN_PATH=$SKEIN_PLUGIN_PATH:$b/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so   # split.phpt: both on one card
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
exts="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
status=0
(cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$here/bindings/php/tests/ggml" >"$out" 2>&1) || status=1
grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
rm -f "$out"
exit $status
