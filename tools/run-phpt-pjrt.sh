#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/run-phpt-pjrt.sh <php binary> <build dir> [run-tests.php flags]
# The phpt tests of php-skein's pjrt part (bindings/php/tests/pjrt) with the pjrt plugin loaded; SKEIN_PJRT_PLUGIN names the PJRT plugin's file
# (XLA's CUDA plugin: jax_plugins/xla_cuda12/xla_cuda_plugin.so of the jax-cuda12-pjrt wheel). Without it the tests skip.
# SKEIN_PJRT_CPU_PLUGIN names XLA's CPU plugin (libpjrt_cpu.so): bindings/php/tests/pjrt-cpu then run with it and 4 host devices (SPMD partitioning).
php=$1 b=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)
export SKEIN_PLUGIN_PATH=$b/cmake/plugins/pjrt/libskein-backend-pjrt.so
[ -f "$b/cmake/plugins/ggml/libskein-backend-ggml.so" ] && SKEIN_PLUGIN_PATH=$SKEIN_PLUGIN_PATH:$b/cmake/plugins/ggml/libskein-backend-ggml.so   # (inference on ggml of what XLA trained)
export SKEIN_PROFILE=none
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-3}   # (XLA's own logging off)
out=$(mktemp)
exts="-d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so"
status=0
(cd "$b/php" && NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$here/bindings/php/tests/pjrt" >"$out" 2>&1) || status=1
if [ -n "$SKEIN_PJRT_CPU_PLUGIN" ]; then
	(cd "$b/php" && SKEIN_PJRT_PLUGIN=$SKEIN_PJRT_CPU_PLUGIN SKEIN_PJRT_CPU_DEVICES=4 NO_INTERACTION=1 REPORT_EXIT_STATUS=1 TEST_PHP_EXECUTABLE=$php $php run-tests.php -n -q --no-color --show-diff $exts "$@" "$here/bindings/php/tests/pjrt-cpu" >>"$out" 2>&1) || status=1
fi
grep -vE "^(PASS|SKIP) |^(PHP|INI actual|More .INIs|CWD|Extra dirs|VALGRIND|ZEND_VERSION|PHP_SAPI|PHP_OS|=====)" "$out" | grep -v "autoupdate\|libtool\|top level"
rm -f "$out"
exit $status
