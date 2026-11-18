#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/run-phpt.sh <php binary> <build dir> <test dir> [run-tests.php flags]   (the test dir's *.phpt, onnx/ (libskein's ONNX importer and writer) and test-ext/tests)
# Runs a phpt directory twice: with ext-buffers and php-skein (tests that need the test extension skip), then with the test extension
# loaded as well (it is also a libskein plugin: SKEIN_PLUGIN_PATH points at it). Exit status 1 if either run fails.
php=$1 b=$2 t=$3; shift 3
status=0
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
base="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
for pass in base test; do
  exts=$base
  if [ $pass = test ]; then exts="$base -d extension=$b/test-ext/modules/skein_test.so"; export SKEIN_PLUGIN_PATH=$b/test-ext/modules/skein_test.so; fi
  echo "--- pass: $pass"
  (cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$t"/*.phpt "$t/onnx" "$t/test-ext/tests" >"$out" 2>&1) || status=1
  grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
done
rm -f "$out"
exit $status
