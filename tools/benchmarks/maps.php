<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// auto_prepend_file for the suite's Skein processes: at exit, the libraries the process has mapped (Linux: /proc/self/maps) go to $BENCH_MAPS, which suite.php maps checks
register_shutdown_function(function () { if ($f = getenv('BENCH_MAPS')) file_put_contents($f, @file_get_contents('/proc/self/maps') ?: '', FILE_APPEND); });
