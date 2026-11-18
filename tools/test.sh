#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/test.sh [build dir]   - builds out of tree (tools/build.sh), runs the C tests (CTest) and the phpt suites of php-skein.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
b=${1:-${BUILD:-/tmp/skein-build}}
"$here/tools/build.sh" "$b"
(cd "$b/cmake" && ctest --output-on-failure)
exec "$here/tools/run-phpt.sh" ${PHP_BIN:-/usr/bin}/php "$b" "$here/bindings/php/tests"
