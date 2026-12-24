<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// auto_prepend_file for the suite's Skein processes: at exit, the libraries the process has mapped go to $BENCH_MAPS (Linux: /proc/self/maps; macOS: lsof), which suite.php maps checks
register_shutdown_function(function () {
    if (!($f = getenv('BENCH_MAPS'))) return;
    $m = @file_get_contents('/proc/self/maps');
    if ($m === false || $m === '') $m = implode("\n", array_map(fn($l) => "0 " . substr($l, 1), array_filter(explode("\n", (string)shell_exec('lsof -p ' . getmypid() . ' -Fn 2>/dev/null')), fn($l) => $l !== '' && $l[0] === 'n')));
    file_put_contents($f, $m, FILE_APPEND);
});
