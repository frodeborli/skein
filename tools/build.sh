#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/build.sh [build dir]   - builds libskein and the plugins (CMake), ext-buffers (copied from BUFFERS_SRC, default ext-buffers
# beside this repository, README-PHP.md: Install), php-skein and its test extension, out of tree. PHP_BIN=/path/to/bin selects another PHP installation;
# CMAKE_ARGS are passed to CMake (e.g. -DSKEIN_ASAN=ON). JOBS sets the parallel jobs (default: the number of processors). Prints compiler warnings and errors; exit status 1 if any.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
dst=${1:-${BUILD:-/tmp/skein-build}}
bin=${PHP_BIN:-$(dirname "$(command -v phpize || echo /usr/bin/phpize)")}   # (the phpize first on PATH: Homebrew's on macOS once its bin is first)
bsrc=${BUFFERS_SRC:-$here/../ext-buffers}
jobs=${JOBS:-$(nproc 2>/dev/null || echo 4)}
cflags="-O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers ${EXTRA_CFLAGS:-}"
mkdir -p "$dst"
log=$dst/build.log
cfg=$dst/configure.log   # phpize's and configure's output (apart: build.log is scanned for compiler warnings)
: >"$log"; : >"$cfg"
# 1. libskein and the plugins
cmake -S "$here" -B "$dst/cmake" $CMAKE_ARGS >>"$log" 2>&1 || { cat "$log" >&2; exit 1; }
cmake --build "$dst/cmake" -j "$jobs" >>"$log" 2>&1 || { cat "$log" >&2; exit 1; }   # (any generator: Make, Ninja)
# 2. ext-buffers
# copies through tar (plain reads and writes; cp has hung on a ZFS source while the pool was slow to commit)
copydir() { mkdir -p "$2" && tar -C "$1" --exclude=.git -cf - . | tar -C "$2" -xf -; }
[ -f "$bsrc/config.m4" ] || { echo "no ext-buffers sources in $bsrc (BUFFERS_SRC: README-PHP.md, Install)" >&2; exit 1; }
rm -rf "$dst/buffers" && copydir "$bsrc" "$dst/buffers"
(cd "$dst/buffers" && $bin/phpize >>"$cfg" 2>&1 && ./configure --enable-buffers --with-php-config=$bin/php-config CFLAGS="$cflags" >>"$cfg" 2>&1 && make -j"$jobs" >>"$log" 2>&1) || { tail -20 "$cfg" >&2; cat "$log" >&2; exit 1; }
mkdir -p "$dst/inc/ext/buffers" "$dst/inc/ext/skein"
cp "$dst/buffers/php_buffers_api.h" "$dst/buffers/dlpack.h" "$dst/inc/ext/buffers/"
# 3. php-skein
rm -rf "$dst/php" && copydir "$here/bindings/php" "$dst/php"
(cd "$dst/php" && rm -rf tests/test-ext && $bin/phpize >>"$cfg" 2>&1 && ./configure --with-skein --with-skein-include="$here/core/include" --with-skein-lib="$dst/cmake/core" --with-php-config=$bin/php-config CFLAGS="$cflags -I$dst/inc -I$here/core/include" LDFLAGS="-Wl,-rpath,$dst/cmake/core" >>"$cfg" 2>&1 && make -j"$jobs" >>"$log" 2>&1) || { tail -20 "$cfg" >&2; cat "$log" >&2; exit 1; }
cp "$dst/php/php_skein_api.h" "$dst/inc/ext/skein/"
# 4. the test extension (a backend plugin and PHP helpers in one shared object)
rm -rf "$dst/test-ext" && copydir "$here/bindings/php/tests/test-ext" "$dst/test-ext"
(cd "$dst/test-ext" && $bin/phpize >>"$cfg" 2>&1 && ./configure --enable-skein-test --with-php-config=$bin/php-config CFLAGS="$cflags -I$dst/inc -I$here/core/include" LDFLAGS="-L$dst/cmake/core -Wl,-rpath,$dst/cmake/core" >>"$cfg" 2>&1 && make -j"$jobs" >>"$log" 2>&1) || { tail -20 "$cfg" >&2; cat "$log" >&2; exit 1; }
# warnings fail the build on Linux (GCC); on macOS clang warns about the SDK's and PHP's headers too: only errors fail it there. Not
# ext-buffers' copy of PHP's IR (extras/ir, upstream code unmodified): under -fsanitize GCC finds a -Wmaybe-uninitialized there that
# cannot happen (round 97, ir_mem2ssa.c: defs and order are set whenever ssa_vars is, and freed only then); its errors still fail the build.
# (on stderr, as every failure here: tools/asan.sh sends stdout to /dev/null, and round 97's ASan gate failed with an empty log)
if [ "$(uname)" = Darwin ]; then pat="error:"; else pat="warning:|error:"; fi
if grep -E "$pat" "$log" | grep -v "^ld: warning" | grep -v "/buffers/extras/ir/.*warning:" >&2; then exit 1; fi
echo "built $dst: cmake/core/libskein.so, buffers/modules/buffers.so, php/modules/skein.so, test-ext/modules/skein_test.so"
