<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The parent of the scenario gate (plain php, loads no Skein): runs each scenario file in a process of its own, in a pseudo terminal (libskein prints
 * its hints, one "compile:" line per compile, to a terminal only), reads the markers lib.php's functions print, and checks
 *   - the compiles of each phase (hint lines of compiles not on the reference backend, the scenario's own oracle) against the phase's bound,
 *   - the time of each steady step against baseline.json (times a generous 3: only a big regression), recorded with --record,
 * and prints one table. Exit 1 when anything failed.
 * usage: php run.php [--record] [--factor 3] [--only file.php] [name filter]       needs BUILD (tools/build.sh's dir); SC_DEVICE picks the device
 */
$o = getopt('', ['record', 'factor:', 'only:'], $rest);
$filter = $argv[$rest] ?? '';
$B = getenv('BUILD') ?: exit("run.php: BUILD is the build directory\n");
$factor = (float)($o['factor'] ?? 3.0);
$files = isset($o['only']) ? [$o['only']] : array_values(array_filter(['llm.php', 'train.php', 'place.php', 'lang.php'], fn($f) => is_file(__DIR__ . "/$f")));
$exts = '';
foreach (['intl', 'mbstring'] as $e) if (!in_array($e, array_map('strtolower', get_loaded_extensions()), true) && is_file(ini_get('extension_dir') . "/$e.so")) $exts .= " -d extension=$e";   // (shared at home, compiled in or absent elsewhere)
$php = "php -n$exts -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so";
$env = 'SKEIN_PROFILE=none SKEIN_PLUGIN_PATH=' . escapeshellarg(getenv('SKEIN_PLUGIN_PATH') ?: "$B/cmake/plugins/ggml/libskein-backend-ggml.so");
$base = __DIR__ . '/baseline.json';
$baseline = is_file($base) ? json_decode(file_get_contents($base), true) : [];
$host = gethostname();
$rows = []; $bad = 0; $times = [];
foreach ($files as $f) {
    $cmd = "env $env $php " . escapeshellarg(__DIR__ . "/$f") . ($filter !== '' ? ' ' . escapeshellarg($filter) : '');
    $out = (string)shell_exec('script -qec ' . escapeshellarg($cmd) . ' /dev/null 2>&1');
    $n = 0; $device = '?'; $seen = 0;
    foreach (explode("\n", str_replace("\r", '', $out)) as $l) {
        if (str_contains($l, 'skein: compile:') && !str_contains($l, ' on reference,')) { $n++; continue; }
        if (!str_starts_with($l, '@@')) { if (preg_match('/Fatal error|Warning:|Notice:|Deprecated:/', $l)) { $rows[] = ['PROCESS', $f, 'FAIL', $l]; $bad++; } continue; }
        $seen++;
        [$k, $rest2] = array_pad(explode(' ', substr($l, 2), 2), 2, '');
        if ($k === 'DEVICE') $device = $rest2;
        elseif ($k === 'PHASE') {
            [$name, $max] = [substr($rest2, 0, strrpos($rest2, ' ')), (int)substr($rest2, strrpos($rest2, ' ') + 1)];
            $ok = $n <= $max; $bad += !$ok;
            $rows[] = ['compiles', $name, $ok ? 'PASS' : 'FAIL', "$n (at most $max)"]; $n = 0;
        } elseif ($k === 'TIME') { [$name, $s] = explode(' ', $rest2); $times[$name] = (float)$s; }
        elseif ($k === 'OK') { $rows[] = ['scenario', $rest2, 'PASS', '']; $n = 0; }
        elseif ($k === 'FAIL') { $rows[] = ['scenario', explode(':', $rest2)[0], 'FAIL', trim(substr($rest2, strpos($rest2, ':') + 1))]; $bad++; $n = 0; }
    }
    if (!$seen) { $rows[] = ['PROCESS', $f, 'FAIL', 'printed no markers: ' . substr(trim($out), -300)]; $bad++; }
}
$key = $host . "|" . $device;
if (isset($o['record'])) {   // (a checkout read-only on this machine, black's: the line printed is merged into baseline.json by hand)
    $baseline[$key] = $times + ($baseline[$key] ?? []);
    echo 'BASELINE ', json_encode([$key => $times]), "\n";
    if (is_writable(__DIR__)) file_put_contents($base, json_encode($baseline, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES) . "\n");
}
foreach ($times as $name => $s) {
    $b = $baseline[$key][$name] ?? null;
    if ($b === null) { $rows[] = ['time', $name, 'NEW', sprintf('%.2f ms (no baseline: run with --record)', $s * 1e3)]; continue; }
    $ok = $s <= max($factor * $b, $b + 0.002);   // (a step of a tenth of a millisecond is noise: at least 2 ms more is needed to be a regression)
    $bad += !$ok;
    $rows[] = ['time', $name, $ok ? 'PASS' : 'FAIL', sprintf('%.2f ms, baseline %.2f ms (limit %.0fx)', $s * 1e3, $b * 1e3, $factor)];
}
if (!array_filter($rows, fn($r) => $r[0] === 'scenario')) { $rows[] = ['PROCESS', 'all', 'FAIL', 'no scenario ran' . ($filter !== '' ? " (the filter '$filter' names none)" : '')]; $bad++; }   // (a run that checked nothing is not a pass)
foreach ($rows as $r) printf("%-9s %-52s %-5s %s\n", ...$r);
echo $bad ? "\nSCENARIOS FAILED: $bad\n" : "\nscenarios passed (" . count($rows) . " checks)\n";
exit($bad ? 1 : 0);
