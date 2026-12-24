<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * suite.php: the standard benchmark suite's bookkeeping (suite.sh runs the measurements; this reads their logs and keeps the history).
 *   suite.php parse <kind> <log> <benchmark>   one raw line {benchmark, metric, value, unit} per figure of a log. kind: batch | prefill | train-lm | train-vision | ck | attention | llama-batched | llama-bench
 *   suite.php append <raw.jsonl>               median and spread of each (benchmark, metric) over the repetitions; one line each appended to history.jsonl, flagged
 *                                              against the machine's previous line of the same figure (meta from BENCH_* in the environment)
 *   suite.php report                           writes docs/benchmarks/history.md: the machine's latest run against the previous one and the baselines
 *   suite.php maps <maps.txt> <build dir> ...  exit 1 if a Skein or buffers library was loaded from anywhere but the build dir (or an allowed directory)
 * History: /home-lvm/frode/skein/runs/bench/history.jsonl; baselines: .../baselines.json (override: BENCH_DIR).
 */
$dir = getenv('BENCH_DIR') ?: '/home-lvm/frode/skein/runs/bench';
$cmd = $argv[1] ?? '';
const LOWER_BETTER = ['s', 'us', 's/step', 'ms'];
$better = fn(string $unit): int => in_array($unit, LOWER_BETTER, true) ? -1 : 1;

if ($cmd === 'parse') {
    [, , $kind, $log, $bm] = $argv;
    $out = [];
    $add = function (string $metric, $v, string $unit) use (&$out, $bm) { if ($v !== null) $out[] = ['benchmark' => $bm, 'metric' => $metric, 'value' => round((float)$v, 4), 'unit' => $unit]; };
    $txt = file_get_contents($log);
    $lines = preg_split('/\R/', $txt);
    foreach ($lines as $l) {
        $j = $l !== '' && $l[0] === '{' ? json_decode($l, true) : null;
        switch ($kind) {
            case 'batch': if ($j && isset($j['B'])) $add("decode_B{$j['B']}_tok_s", $j['decode_tok_s'], 'tok/s'); break;
            case 'prefill': if ($j && isset($j['prefill'])) { $add("prefill_{$j['prefill']}_tok_s", $j['prompt_tok_s'], 'tok/s'); $add("prefill_{$j['prefill']}_first_run_s", $j['first_run_s'], 's'); } break;
            case 'train-lm': if (preg_match('/first step ([\d.]+) s .*?([\d.]+) s\/step, ([\d.]+) tokens\/s/', $l, $m)) { $add('train_tok_s', $m[3], 'tok/s'); $add('train_first_step_s', $m[1], 's'); } break;
            case 'train-vision': if (preg_match('/first step ([\d.]+) s .*?([\d.]+) s\/step, ([\d.]+) images\/s/', $l, $m)) { $add('train_img_s', $m[3], 'img/s'); $add('train_first_step_s', $m[1], 's'); } break;
            case 'llama-batched': if (preg_match('/^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|/', $l, $m) && in_array((int)$m[3], [1, 8, 32])) $add("decode_B{$m[3]}_tok_s", $m[4], 'tok/s'); break;
            case 'llama-bench': if ($j && isset($j['n_prompt'])) { if ($j['n_prompt'] > 0) $add("prefill_{$j['n_prompt']}_tok_s", $j['avg_ts'], 'tok/s'); elseif (($j['n_gen'] ?? 0) > 0) $add('decode_B1_tok_s', $j['avg_ts'], 'tok/s'); } break;
        }
    }
    if ($kind === 'ck') {
        $steps = [];
        foreach ($lines as $l) if (preg_match('/^step (\d+): ([\d.]+) s/', $l, $m)) $steps[(int)$m[1]] = (float)$m[2];
        if (count($steps) > 3) { $add('step_first_s', $steps[0], 's'); $warm = array_slice($steps, 2); $add('step_s', array_sum($warm) / count($warm), 's/step'); }
        if (preg_match('/^card: (\d+) MiB/m', $txt, $m)) $add('card_peak_mib', $m[1], 'MiB');
    }
    if ($kind === 'attention') foreach ($lines as $l)
        if (preg_match('/attention: \d+ heads over \d+, (\d+) queries over (\d+) keys on (\S+) measured in [\d.]+ ms: the backend\'s ([\d.]+) us, flashAttention ([\d.]+) us, flashDecoding ([\d.]+) us/', $l, $m)) {
            $k = "{$m[1]}x{$m[2]}";
            $add("attn_{$k}_backend_us", $m[4], 'us'); $add("attn_{$k}_flashAttention_us", $m[5], 'us');
            if ($m[1] == 1) $add("attn_{$k}_flashDecoding_us", $m[6], 'us');
        }
    foreach ($out as $o) echo json_encode($o), "\n";
    exit(0);
}

if ($cmd === 'maps') {   // maps <maps.txt> <build dir> [allowed dir ...]
    $build = rtrim($argv[3], '/'); $allowed = array_map(fn($a) => rtrim($a, '/'), array_slice($argv, 4));
    $paths = [];
    foreach (file($argv[2], FILE_IGNORE_NEW_LINES) as $l) if (preg_match('~(/\S+\.(?:so|dylib)[\d.]*)$~', $l, $m) && preg_match('~skein|buffers|ggml~i', basename($m[1]))) $paths[$m[1]] = 1;
    $bad = [];
    foreach (array_keys($paths) as $p) {
        $ok = str_starts_with($p, "$build/");
        foreach ($allowed as $a) $ok = $ok || str_starts_with($p, "$a/");
        if (!$ok) $bad[] = $p;
    }
    if (!isset($paths) || !array_filter(array_keys($paths), fn($p) => str_contains($p, 'libskein'))) { fwrite(STDERR, "no libskein among the loaded libraries\n"); exit(1); }
    if ($bad) { fwrite(STDERR, "loaded from outside the build dir: " . implode(' ', $bad) . "\n"); exit(1); }
    echo implode(' ', array_keys($paths)), "\n";
    exit(0);
}

if ($cmd === 'rebase') {   // rebase <raw.jsonl> <competitor> <machine> <reason> <driver> <llama commit>: new stored figures for a competitor (medians of the raw lines), and why
    $f = "$dir/baselines.json"; $j = json_decode(file_get_contents($f), true); $raw = [];
    foreach (file($argv[2], FILE_IGNORE_NEW_LINES) as $l) if ($l !== '') { $r = json_decode($l, true); $raw["{$r['benchmark']}\t{$r['metric']}"][] = $r['value']; }
    foreach ($j['baselines'] as &$b) if ($b['competitor'] === $argv[3] && ($b['machine'] ?? '') === $argv[4] && isset($raw["{$b['benchmark']}\t{$b['metric']}"])) {
        $v = $raw["{$b['benchmark']}\t{$b['metric']}"]; sort($v); $b['value'] = round($v[intdiv(count($v), 2)], 2); $b['measured'] = date('Y-m-d'); $b['source'] = 'remeasured by tools/benchmarks/suite.sh: ' . $argv[5];
    }
    unset($b);
    $j['environment'][$argv[4]]['driver'] = $argv[6]; $j['remeasured'][] = ['date' => date('c'), 'competitor' => $argv[3], 'machine' => $argv[4], 'why' => $argv[5]];
    file_put_contents($f, json_encode($j, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES)); exit(0);
}
if ($cmd === 'addbase') {   // addbase <raw.jsonl> <competitor> <machine> <version> <setup> <source>: stored figures (medians of the raw lines' values) of a server or framework measured with this suite's harness
    $f = "$dir/baselines.json"; $j = json_decode(file_get_contents($f), true);
    $grp = [];
    foreach (file($argv[2], FILE_IGNORE_NEW_LINES) as $l) if (($r = json_decode($l, true)) && isset($r['metric'])) { $k = $r['benchmark'] . "\t" . $r['metric']; $grp[$k]['r'] = $r; $grp[$k]['v'][] = $r['value']; }
    foreach ($grp as $g) {
        $r = $g['r']; sort($g['v']); $r['value'] = round($g['v'][intdiv(count($g['v']), 2)], 4);
        $j['baselines'] = array_values(array_filter($j['baselines'], fn($b) => !($b['competitor'] === $argv[3] && ($b['machine'] ?? '') === $argv[4] && $b['benchmark'] === $r['benchmark'] && $b['metric'] === $r['metric'])));
        $j['baselines'][] = ['competitor' => $argv[3], 'benchmark' => $r['benchmark'], 'metric' => $r['metric'], 'value' => $r['value'], 'unit' => $r['unit'], 'machine' => $argv[4], 'version' => $argv[5], 'setup' => $argv[6], 'source' => $argv[7], 'measured' => date('Y-m-d')];
    }
    file_put_contents($f, json_encode($j, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES)); exit(0);
}
$hist = "$dir/history.jsonl";
$readHist = fn() => is_file($hist) ? array_values(array_filter(array_map(fn($l) => json_decode($l, true), file($hist, FILE_IGNORE_NEW_LINES)))) : [];

if ($cmd === 'append') {
    $raw = [];
    foreach (file($argv[2], FILE_IGNORE_NEW_LINES) as $l) if ($l !== '') { $j = json_decode($l, true); $raw["{$j['benchmark']}\t{$j['metric']}"][] = $j; }
    $H = $readHist(); $e = fn($k, $d = '') => getenv("BENCH_$k") ?: $d;
    $fh = fopen($hist, 'a'); $n = 0;
    foreach ($raw as $rs) {
        $v = array_column($rs, 'value'); sort($v); $c = count($v);
        $med = $c % 2 ? $v[intdiv($c, 2)] : ($v[$c / 2 - 1] + $v[$c / 2]) / 2;
        $spread = $med != 0 ? ($v[$c - 1] - $v[0]) / abs($med) : 0;
        $line = ['commit' => $e('COMMIT'), 'dirty' => (int)$e('DIRTY', '0'), 'machine' => $e('MACHINE'), 'device' => $e('DEVICE'), 'driver' => $e('DRIVER'), 'libs' => $e('LIBS'), 'ggml' => $e('GGML'),
            'benchmark' => $rs[0]['benchmark'], 'metric' => $rs[0]['metric'], 'value' => round($med, 4), 'unit' => $rs[0]['unit'], 'repetitions' => $c, 'spread' => round($spread, 4),
            'values' => array_column($rs, 'value'), 'date' => date('c'), 'run' => $e('RUN')];
        $prev = null;
        foreach (array_reverse($H) as $h) if ($h['machine'] === $line['machine'] && $h['benchmark'] === $line['benchmark'] && $h['metric'] === $line['metric'] && $h['run'] !== $line['run']) { $prev = $h; break; }
        if ($prev && $prev['value'] != 0) {
            $band = max(0.03, 1.5 * max($prev['spread'], $spread));
            $d = ($line['value'] - $prev['value']) / abs($prev['value']) * $better($line['unit']);
            $line['prev'] = $prev['value']; $line['change'] = round($d, 4); $line['band'] = round($band, 4);
            $line['flag'] = $d > $band ? 'improvement' : ($d < -$band ? 'regression' : 'noise');
        } else $line['flag'] = 'new';
        fwrite($fh, json_encode($line, JSON_UNESCAPED_SLASHES) . "\n"); $n++;
    }
    fclose($fh); fwrite(STDERR, "appended $n lines\n");
    exit(0);
}

if ($cmd === 'report') {
    $H = $readHist(); $B = json_decode(file_get_contents("$dir/baselines.json"), true)['baselines'] ?? [];
    $root = dirname(__DIR__, 2);
    $md = "# Benchmark history\n\nGenerated by `tools/benchmarks/suite.php report` from `runs/bench/history.jsonl` and `runs/bench/baselines.json`; do not edit.\n"
        . "Each figure is the median of its repetitions (spread: (max - min) / median). Change: against the machine's previous run, in the good direction; a change inside the noise band (3%, or 1.5 times the larger spread) is not flagged.\n"
        . "WIN: Skein is ahead of a stored competitor figure. The competitors are not re-run each time: their version and setup are in `baselines.json`.\n";
    $machines = array_values(array_unique(array_column($H, 'machine')));
    foreach ($machines as $mach) {
        $rows = array_values(array_filter($H, fn($h) => $h['machine'] === $mach));
        $runs = array_values(array_unique(array_column($rows, 'run')));
        $cur = end($runs); $pre = count($runs) > 1 ? $runs[count($runs) - 2] : null;
        $curRows = array_filter($rows, fn($h) => $h['run'] === $cur);
        $first = reset($curRows);
        $md .= "\n## {$mach}: {$first['device']}, run $cur, commit " . substr($first['commit'], 0, 8) . ($first['dirty'] ? ' (DIRTY)' : '') . "\n\n";
        $md .= "Driver {$first['driver']}. Previous run: " . ($pre ? $pre : 'none') . ".\n\n| benchmark | metric | value | unit | spread | previous | change | flag | competitors (stored) |\n|---|---|---|---|---|---|---|---|---|\n";
        foreach ($curRows as $h) {
            $comp = []; $win = false;
            foreach ($B as $b) if ($b['benchmark'] === $h['benchmark'] && $b['metric'] === $h['metric'] && ($b['machine'] ?? $mach) === $mach) {
                $ahead = $better($h['unit']) * ($h['value'] - $b['value']) > 0; $old = str_contains($b['competitor'], '(old'); $win = $win || ($ahead && !$old);
                $comp[] = "{$b['competitor']} " . $b['value'] . ($ahead ? ($old ? ' (ahead; old version, no win)' : ' (WIN)') : sprintf(' (%.0f%% of it)', $b['value'] ? 100 * $h['value'] / $b['value'] * ($better($h['unit']) > 0 ? 1 : 0) : 0));
                if ($better($h['unit']) < 0) $comp[count($comp) - 1] = "{$b['competitor']} {$b['value']}" . ($ahead ? ($old ? ' (ahead; old)' : ' (WIN)') : '');
            }
            $pr = $h['prev'] ?? null;
            $md .= sprintf("| %s | %s | %s | %s | %.1f%% | %s | %s | %s | %s |\n", $h['benchmark'], $h['metric'], $h['value'], $h['unit'], 100 * $h['spread'], $pr ?? '', isset($h['change']) ? sprintf('%+.1f%%', 100 * $h['change']) : '',
                $h['flag'] === 'noise' ? '' : $h['flag'], ($win ? 'WIN: ' : '') . implode('; ', $comp));
        }
    }
    $md .= "\n## Competitor baselines\n\n| benchmark | metric | competitor | value | machine | version | setup | source | measured |\n|---|---|---|---|---|---|---|---|---|\n";
    foreach ($B as $b) $md .= "| {$b['benchmark']} | {$b['metric']} | {$b['competitor']} | {$b['value']} | " . ($b['machine'] ?? '') . " | {$b['version']} | {$b['setup']} | {$b['source']} | {$b['measured']} |\n";
    if (is_file("$dir/notes.md")) $md .= "\n## Notes on the latest runs\n\n" . file_get_contents("$dir/notes.md");
    file_put_contents("$root/docs/benchmarks/history.md", $md);
    exit(0);
}
fwrite(STDERR, "usage: suite.php parse|append|report|maps ...\n"); exit(2);
