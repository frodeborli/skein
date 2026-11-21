#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# tools/asan-count.sh counts a UBSan runtime error that names skein code (round 84: the ASan gate counted 0 of these lines), and not a report
# about other code
set -e
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
here=$(cd "$(dirname "$0")/.." && pwd)
echo "/usr/include/c++/13/bits/stl_vector.h:1128:9: runtime error: reference binding to null pointer of type 'int'" > "$d/ubsan.1"
n=$("$here/tools/asan-count.sh" "$d"); [ "$n" = 0 ] || { echo "a report about other code counted: $n"; exit 1; }
echo "/home/user/skein/core/src/lang/interp.cpp:150:50: runtime error: null pointer passed as argument 1, which is declared to never be null" > "$d/stderr.log"
n=$("$here/tools/asan-count.sh" "$d"); [ "$n" = 1 ] || { echo "a UBSan line naming skein code counted $n times, not once"; exit 1; }
echo "asan-count: ok"
