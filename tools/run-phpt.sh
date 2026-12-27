#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/run-phpt.sh <php binary> <build dir> <test dir> [run-tests.php flags]   (the test dir's *.phpt, onnx/ (libskein's ONNX importer and writer) and test-ext/tests)
# Runs a phpt directory twice: with ext-buffers and php-skein (tests that need the test extension skip), then with the test extension
# loaded as well (it is also a libskein plugin: SKEIN_PLUGIN_PATH points at it); a third time with the build's ggml plugin where it has one
# (SKEIN_PHPT_NO_GGML=1: not). A GPU is then used: run it under the GPU lock. Exit status 1 if any run fails.
php=$1 b=$2 t=$3; shift 3
status=0
# (round 103) given -jN (N > 1): the run sets SKEIN_PHPT_PARALLEL, and the timing tests run after it without -j (serial_flags: the flags but -j)
par= serial_flags=
for f in "$@"; do case $f in -j1) serial_flags="$serial_flags $f";; -j*) par=1;; *) serial_flags="$serial_flags $f";; esac; done
export TEST_TIMEOUT=${TEST_TIMEOUT:-240}   # run-tests.php's 60 s: grad_fd.phpt takes 40 s alone and fails as a timeout when the machine is loaded (the gate runs beside other jobs)
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
base="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
# (0.1.0-beta2) a third pass with the build's ggml plugin, where it has one: the default project then runs these tests on its GPU (ggml-cuda,
# ggml-metal), which the base pass (the reference backend only) never did: wrong values and crashes of ggml-cuda hid there
ggml=$b/cmake/plugins/ggml/libskein-backend-ggml.so
passes="base test"
[ -f "$ggml" ] && [ -z "$SKEIN_PHPT_NO_GGML" ] && passes="$passes ggml"
for pass in $passes; do
  exts=$base files="$t/onnx $t/test-ext/tests"
  if [ $pass = test ]; then exts="$base -d extension=$b/test-ext/modules/skein_test.so"; export SKEIN_PLUGIN_PATH=$b/test-ext/modules/skein_test.so; fi
  if [ $pass = ggml ]; then export SKEIN_PLUGIN_PATH=$ggml; files="$t/onnx"; fi
  echo "--- pass: $pass"
  (cd "$b/php" && SKEIN_PHPT_PARALLEL=$par NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$t"/*.phpt $files >"$out" 2>&1) || status=1
  grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
  # (round 103) timing tests (their SKIPIF names SKEIN_PHPT_PARALLEL) skip in a parallel run and run here, one at a time
  serial=$(grep -l SKEIN_PHPT_PARALLEL "$t"/*.phpt 2>/dev/null)
  if [ -n "$par" ] && [ -n "$serial" ]; then
    echo "--- pass: $pass, timing tests one at a time"
    (cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts $serial_flags $serial >"$out" 2>&1) || status=1
    grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
  fi
done
rm -f "$out"
exit $status
