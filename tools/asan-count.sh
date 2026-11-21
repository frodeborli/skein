#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/asan-count.sh <report dir>   - prints the number of lines of the sanitizer reports in <report dir> that name skein code (a path or
# library of skein, or its C API's ps_/sk_ names): what tools/asan.sh fails on. tools/asan.sh puts the reports there, and the stderr of the
# programs it runs outside PHP (UBSan's runtime errors of core_smoke and skl went to stderr, not to log_path, and were not counted: round 84)
cat "$1"/* 2>/dev/null | grep -cE "skein|libskein|ps_|sk_" || true
