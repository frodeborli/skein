#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/asan.sh [build dir (default $BUILD-asan, /tmp/skein-build-asan)] [test dir]   - builds everything with AddressSanitizer/UBSan (libskein, plugins, ext-buffers, php-skein, the
# test extension) and runs the phpt suite with libasan preloaded into an uninstrumented PHP (USE_ZEND_ALLOC=0: every allocation is a malloc,
# so LeakSanitizer sees it). Reports go to <build dir>/asan/; any report that names skein code fails. Also runs the C smoke test and SkeinLang's
# conformance suite (tools/skl), interpreted and lowered onto the reference backend.
# RUNNER=run-phpt-ggml.sh runs the ggml plugin's suite instead of the core one (CMAKE_ARGS selects the plugins to build).
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
b=${1:-${BUILD:-/tmp/skein-build}-asan}
t=${2:-$here/bindings/php/tests}
CMAKE_ARGS="-DSKEIN_ASAN=ON -DCMAKE_BUILD_TYPE=Debug $CMAKE_ARGS" EXTRA_CFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" "$here/tools/build.sh" "$b" >/dev/null
rm -rf "$b/asan" && mkdir -p "$b/asan"
export ASAN_OPTIONS="detect_leaks=1:log_path=$b/asan/report:halt_on_error=0:detect_odr_violation=0:protect_shadow_gap=0"   # protect_shadow_gap=0: the CUDA driver maps memory where the shadow gap would be
export UBSAN_OPTIONS="print_stacktrace=1:log_path=$b/asan/ubsan"
export LSAN_OPTIONS="suppressions=$here/tools/lsan.supp"
# (the stderr of the programs outside PHP into the reports too: UBSan's runtime errors went there, not to log_path; round 84)
"$b/cmake/tests/core_smoke" 2>>"$b/asan/stderr.log"
"$b/cmake/tests/lang_states" reference >/dev/null 2>>"$b/asan/stderr.log"   # (round 87: SkeinLang's states over several runs; a read of freed memory was in no ASan path)
"$b/cmake/tests/skl" test "$here/skeinlang/conformance" >"$b/skl-conformance.out" 2>>"$b/asan/stderr.log" || { grep -v "^ok" "$b/skl-conformance.out"; exit 1; }
tail -1 "$b/skl-conformance.out"
"$b/cmake/tests/skl" test --lower reference "$here/skeinlang/conformance" >"$b/skl-lowered.out" 2>>"$b/asan/stderr.log" || { grep "^FAIL" "$b/skl-lowered.out"; exit 1; }
tail -10 "$b/skl-lowered.out" | grep "^lowered"
export USE_ZEND_ALLOC=0 ZEND_DONT_UNLOAD_MODULES=1
export LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)"
status=0
if [ -n "$RUNNER" ]; then "$here/tools/$RUNNER" /usr/bin/php "$b" || status=1; else "$here/tools/run-phpt.sh" /usr/bin/php "$b" "$t" || status=1; fi
unset LD_PRELOAD
n=$("$here/tools/asan-count.sh" "$b/asan")
echo "sanitizer reports: $(ls "$b/asan" | wc -l) files, $n lines naming skein code"
[ "$n" = 0 ] || { grep -hE "skein|ps_|sk_" "$b"/asan/* | sort | uniq -c | sort -rn | head; status=1; }
exit $status
