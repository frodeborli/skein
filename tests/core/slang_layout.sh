#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# Where libskein finds Slang (core/src/kernel.cpp slang_open()), from the INSTALLED layout, not the build tree: core's install rules run into a
# scratch prefix, and a libskein there is asked whether CUDA kernels can be compiled (slang_find).
#   slang_layout.sh <slang_find> <core build dir> <cmake>
# 1. the bundled copy beside libskein is found, 2. SKEIN_SLANG_LIB overrides it (a path that does not load is the answer: no fallback to the bundled
# copy), 3. the same libskein without the bundled directory and a broken override say why generated kernels are off.
find=$1; core=$2; cmake=$3
tmp=$(mktemp -d "${TMPDIR:-/tmp}/skein-slang-layout.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT
"$cmake" -DCMAKE_INSTALL_PREFIX="$tmp/prefix" -P "$core/cmake_install.cmake" >"$tmp/install.log" 2>&1 || { cat "$tmp/install.log"; echo "FAIL: install"; exit 1; }
lib=$tmp/prefix/lib/libskein.so
[ -f "$lib" ] || lib=$(ls "$tmp"/prefix/lib*/libskein.so 2>/dev/null | head -1)
[ -f "$lib" ] || { echo "FAIL: no installed libskein in $tmp/prefix"; exit 1; }
dir=$(dirname "$lib")
[ -f "$dir/slang/libslang-compiler.so" ] && [ -f "$dir/slang/LICENSE" ] && [ -d "$dir/slang/LICENSES" ] || { echo "FAIL: the install put no Slang and licences beside libskein"; ls -R "$dir/slang"; exit 1; }
[ ! -L "$dir/slang/libslang-compiler.so" ] || { echo "FAIL: installed Slang is a link"; exit 1; }
unset SKEIN_SLANG_LIB
r=$("$find" "$lib"); [ "$r" = available ] || { echo "FAIL 1: the bundled copy was not found: $r"; exit 1; }
r=$(SKEIN_SLANG_LIB="$dir/slang/libslang-compiler.so" "$find" "$lib"); [ "$r" = available ] || { echo "FAIL 2: SKEIN_SLANG_LIB naming a good copy: $r"; exit 1; }
r=$(SKEIN_SLANG_LIB="$tmp/nowhere/libslang-compiler.so" "$find" "$lib")
case $r in *"SKEIN_SLANG_LIB"*"$tmp/nowhere"*) ;; *) echo "FAIL 3: a broken override must be reported, not replaced by the bundled copy: $r"; exit 1;; esac
mv "$dir/slang" "$dir/slang.gone"
r=$(SKEIN_SLANG_LIB="$tmp/prefix/other.so" "$find" "$lib"); case $r in *"SKEIN_SLANG_LIB"*) ;; *) echo "FAIL 4: $r"; exit 1;; esac
cp "$dir/slang.gone/libslang-compiler.so" "$tmp/elsewhere.so"
r=$(SKEIN_SLANG_LIB="$tmp/elsewhere.so" "$find" "$lib"); [ "$r" = available ] || { echo "FAIL 5: the override alone (no bundled copy): $r"; exit 1; }
r=$("$find" "$lib")
case $r in *"Slang's library does not load"*"$dir/slang/libslang-compiler.so"*) ;; *) echo "FAIL 6: a missing bundled copy must say what was tried: $r"; exit 1;; esac
echo "ok: bundled found, override wins, broken ones reported ($r)"
