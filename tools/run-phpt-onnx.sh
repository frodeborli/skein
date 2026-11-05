#!/bin/sh
# usage: tools/run-phpt-onnx.sh <php binary> <build dir> [run-tests.php flags]
# The phpt tests of php-skein's ONNX part with the onnxruntime plugin loaded. The tests skip unless the ONNX Runtime library is found:
# SKEIN_ONNXRUNTIME_LIBRARY (default: the CPU build that tools/fetch-onnxruntime.sh puts in ~/.cache/buffers-onnx).
php=$1 b=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)
: "${SKEIN_ONNXRUNTIME_LIBRARY:=$(ls "${ONNXRUNTIME_CACHE:-$HOME/.cache/buffers-onnx}"/onnxruntime-linux-*-[0-9]*/lib/libonnxruntime.so 2>/dev/null | grep -v gpu | head -1)}"
export SKEIN_ONNXRUNTIME_LIBRARY
export SKEIN_PLUGIN_PATH=$b/cmake/plugins/onnxruntime/libskein-backend-onnxruntime.so
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
exts="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
status=0
(cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$here/bindings/php/tests/onnx" >"$out" 2>&1) || status=1
grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
rm -f "$out"
exit $status
