#!/bin/sh
# usage: tools/fetch-iree-compiler.sh [dir]   - installs the IREE compiler library (libIREECompiler.so, from the iree-base-compiler wheel) into
# ~/.cache/buffers-iree/compiler (or dir). The iree plugin loads it only to compile; modules already compiled need the runtime alone. The version must match
# the runtime (tools/build-iree-runtime.sh: tag v3.13.0).
set -e
ver=${IREE_VERSION:-3.13.0}
dst=${1:-$HOME/.cache/buffers-iree/compiler}
tmp=$(mktemp -d)
python3 -m venv "$tmp/venv"
"$tmp/venv/bin/pip" install -q "iree-base-compiler==$ver"
mkdir -p "$dst"
cp "$tmp"/venv/lib/python*/site-packages/iree/compiler/_mlir_libs/libIREECompiler.so "$tmp"/venv/lib/python*/site-packages/iree/compiler/_mlir_libs/iree-lld "$dst/"
rm -rf "$tmp"
echo "installed $dst/libIREECompiler.so"
