#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/gen-arginfo.sh <php-src's build/gen_stub.php>   - writes the *_arginfo.h of every stub of bindings/php (the PHP 8.3 entries too)
#
# The stubs say @generate-legacy-arginfo 80300 (PHP 8.3 is supported). php-src's gen_stub.php (seen in 8.5's) writes an empty #else branch
# for the namespaced functions on PHP < 8.4: generateVersionDependentFlagCode() cuts the flags at the maximum version with
# array_slice(..., 0, $index), which leaves that version out, so with minimum = maximum = 80300 nothing is left. The extension then has no
# Skein\grad(), Skein\onnx\load() ... on 8.3 (tests/r63_functions.phpt fails). Stock gen_stub.php must not be used on these stubs: this
# script runs a copy with the slice made inclusive ($index + 1) and refuses when that line is not found (a fixed gen_stub.php: check it).
set -e
src=${1:?usage: tools/gen-arginfo.sh path/to/php-src/build/gen_stub.php}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$src" "$tmp/gen_stub.php"
old='$flagsByPhpVersions = array_slice($flagsByPhpVersions, 0, $index, true);'
grep -qF "$old" "$tmp/gen_stub.php" || { echo "gen_stub.php has no '$old': it changed (fixed upstream?); check its PHP 8.3 entries by hand"; exit 1; }
sed -i 's/array_slice(\$flagsByPhpVersions, 0, \$index, true);/array_slice($flagsByPhpVersions, 0, $index + 1, true);/' "$tmp/gen_stub.php"
for s in bindings/php/skein.stub.php bindings/php/ops.stub.php bindings/php/onnx/onnx.stub.php bindings/php/ggml/ggml.stub.php; do
  php "$tmp/gen_stub.php" --force-regeneration "$here/$s" >/dev/null
done
echo "wrote the arginfo of the stubs"
