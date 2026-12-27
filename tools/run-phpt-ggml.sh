#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/run-phpt-ggml.sh <php binary> <build dir> [run-tests.php flags]
# The phpt tests of php-skein's ggml part (bindings/php/tests/ggml) with the ggml plugin loaded (a build with -DSKEIN_PLUGIN_GGML=ON); they skip without it.
php=$1 b=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)
export SKEIN_PLUGIN_PATH=$b/cmake/plugins/ggml/libskein-backend-ggml.so
# (vulkan round 1) a plugin with generated kernels on ggml-vulkan has the text of their error messages: the *_vulkan tests skip without it
grep -q "ggml-vulkan's device memory" "$b/cmake/plugins/ggml/libskein-backend-ggml.so" 2>/dev/null && export SKEIN_PHPT_VULKAN_KERNELS=1
export TEST_TIMEOUT=${TEST_TIMEOUT:-240}   # run-tests.php's 60 s: grad_fd.phpt takes 40 s alone and fails as a timeout when the machine is loaded (the gate runs beside other jobs)
export SKEIN_PROFILE=none   # no device profile: the output must not depend on the user's profile file (run-tests.php drops empty variables)
out=$(mktemp)
echo "progress (run-tests.php output so far): $out"   # (the log below is written at the end: a run that hangs shows where in this file)
exts="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
status=0
# (round 103) given -jN (N > 1): the run sets SKEIN_PHPT_PARALLEL (the timing tests, whose SKIPIF names it, skip) and they run after it
# one at a time (with the flags but -j)
par= serial_flags=
for f in "$@"; do case $f in -j1) serial_flags="$serial_flags $f";; -j*) par=1;; *) serial_flags="$serial_flags $f";; esac; done
(cd "$b/php" && SKEIN_PHPT_PARALLEL=$par NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$here/bindings/php/tests/ggml" >"$out" 2>&1) || status=1
grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
serial=$(grep -l SKEIN_PHPT_PARALLEL "$here"/bindings/php/tests/ggml/*.phpt 2>/dev/null)
if [ -n "$par" ] && [ -n "$serial" ]; then
  echo "--- the timing tests, one at a time"
  (cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts $serial_flags $serial >"$out" 2>&1) || status=1
  grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
fi
rm -f "$out"
exit $status
