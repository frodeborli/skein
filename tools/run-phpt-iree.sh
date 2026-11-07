#!/bin/sh
# usage: tools/run-phpt-iree.sh <php binary> <build dir> [run-tests.php flags]
# (600 s a test: named_ops.phpt compiles about 140 modules when the IREE cache is cold, e.g. after libskein changed)
# The phpt tests of php-skein's iree part (bindings/php/tests/iree) with the iree plugin loaded. Tests that compile need the IREE compiler library
# (SKEIN_IREE_COMPILER, default ~/.cache/buffers-iree/compiler/libIREECompiler.so); GPU tests skip without the device.
php=$1 b=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)
export SKEIN_PLUGIN_PATH=$b/cmake/plugins/iree/libskein-backend-iree.so
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
exts="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
status=0
(cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff --set-timeout 600 $exts "$@" "$here/bindings/php/tests/iree" >"$out" 2>&1) || status=1
grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
rm -f "$out"
exit $status
