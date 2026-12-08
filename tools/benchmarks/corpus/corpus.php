<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * (archs round 11) The corpus run: every recipe of the corpus (cases.json: a recipe, a checkpoint, the devices) on each device, a short greedy decode,
 * three runs of each case in a process of its own:
 *   class   the checkpoint's PHP model class (what the recipe replaces; absent when load() has no class: the recipe's tokens are then compared to nothing)
 *   recipe  the recipe through Skein\models\RecipeLM: the tokens must be the class's, the step time is the recipe's
 *   prof    the recipe again with SKEIN_GGML_OP_TIMES=1 (GGML_CUDA_DISABLE_GRAPHS=1): the nodes of its decode plan timed one by one, by the Skein operation
 *           that made them
 * and writes a ledger: per case the verdict (agrees with the class, differs, fails with the message), the step times of class and recipe, and across the
 * corpus the decode time by "<skein op> > <ggml op> <type>" ranked, marking the ones that are not a named operation of the standard library (a recipe's
 * own arithmetic: where a fast path is missing) with the number of cases and recipes they occur in.
 *
 *   php tools/benchmarks/corpus/corpus.php [--cases FILE] [--steps N] [--only NAME[,NAME]] [--out DIR]
 *
 * Every run loads a model: under gpu.lock, the 40G cap and a time limit as the rules say (this script starts them itself: it takes the lock for one run at a
 * time, or run it under `flock gpu.lock` with CORPUS_LOCK_HELD=1 for the whole corpus; CORPUS_NO_LOCK=1 for the tiny models of its test). The worker mode (--worker) is the driver's.
 */
$root = dirname(__DIR__, 3);
$o = getopt('', ['cases:', 'steps:', 'only:', 'out:', 'worker:', 'device:', 'mode:']);
$cases = json_decode(file_get_contents($o['cases'] ?? __DIR__ . '/cases.json'), true, 512, JSON_THROW_ON_ERROR);
$home = getenv('HOME');
$resolve = fn(string $p) => str_starts_with($p, '~/') ? "$home/" . substr($p, 2) : (str_starts_with($p, '/') ? $p : "$root/$p");

if (isset($o['worker'])) {   // one run of one case: one JSON line on stdout
    require "$root/bindings/php/skein-std/vendor/autoload.php";
    $c = $cases['cases'][(int)$o['worker']];
    $mode = $o['mode'];
    $steps = (int)($o['steps'] ?? 16);
    $out = ['case' => $c['name'], 'device' => $o['device'], 'mode' => $mode];
    try {
        if ($mode === 'prof') putenv('SKEIN_GGML_OP_TIMES=1');
        $t0 = microtime(true);
        $model = Skein\models\load($resolve($c['model']), recipe: $mode === 'class' ? null : $resolve($c['recipe']));
        $out['load_s'] = round(microtime(true) - $t0, 2);
        $out['model'] = get_class($model);
        $gen = new Skein\models\Generator($model, 64, ['backend' => 'ggml', 'device' => $o['device']]);
        $tokens = $times = [];
        $last = microtime(true);
        foreach ($gen->generate($cases['prompt_ids'], $steps) as $t) { $tokens[] = $t; $times[] = (microtime(true) - $last) * 1000; $last = microtime(true); }
        $out += ['tokens' => $tokens, 'first_ms' => round($times[0], 1), 'step_ms' => round(array_sum(array_slice($times, 1)) / max(1, count($times) - 1), 2)];
        if ($mode !== 'class') $out['named'] = $model->recipe()->explain()['named'];
        if ($mode === 'prof') {
            $plans = $model->project()->stats($gen->graph())['plans'] ?? [];
            usort($plans, fn($a, $b) => ($b['backend_info']['run_count'] ?? 0) <=> ($a['backend_info']['run_count'] ?? 0));
            foreach ($plans as $p) if (isset($p['backend_info']['run_op_times'])) { $out['op_total_ns'] = $p['backend_info']['run_op_total_ns']; $out['op_runs'] = $p['backend_info']['run_count']; $out['op_times'] = $p['backend_info']['run_op_times']; break; }
        }
    } catch (Throwable $e) {
        $out['error'] = get_class($e) . ': ' . strtok($e->getMessage(), "\n");
    }
    echo json_encode($out, JSON_UNESCAPED_SLASHES), "\n";
    exit(0);
}

$outDir = $o['out'] ?? "$root/../runs/archs/corpus";
@mkdir($outDir, 0777, true);
$only = isset($o['only']) ? explode(',', $o['only']) : null;
$steps = (int)($o['steps'] ?? 16);
$lock = '/home-lvm/frode/skein/runs/gpu.lock';
$build = getenv('BUILD') ?: '/home-lvm/frode/skein/build/main';
$run = function (int $i, string $device, string $mode) use ($o, $steps, $lock, $build): array {
    $env = ['SKEIN_PROFILE' => 'none', 'SKEIN_PLUGIN_PATH' => getenv('SKEIN_PLUGIN_PATH') ?: "$build/cmake/plugins/ggml/libskein-backend-ggml.so"];
    if ($mode === 'prof') $env['GGML_CUDA_DISABLE_GRAPHS'] = '1';
    $envs = implode(' ', array_map(fn($k, $v) => "$k=" . escapeshellarg($v), array_keys($env), $env));
    $caps = "setsid timeout -k 10 1500 systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 numactl --cpunodebind=0 --membind=0";
    $guard = getenv('CORPUS_NO_LOCK') ? 'timeout -k 10 600' : (getenv('CORPUS_LOCK_HELD') ? $caps : "flock $lock $caps");   // (the caller holds gpu.lock for the whole corpus: CORPUS_LOCK_HELD=1; the test of this tool runs tiny models with neither: CORPUS_NO_LOCK=1)
    $cmd = "$guard env $envs "
        . 'php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring -d extension=' . escapeshellarg("$build/buffers/modules/buffers.so") . ' -d extension=' . escapeshellarg("$build/php/modules/skein.so") . ' '
        . escapeshellarg(__FILE__) . ' --worker ' . $i . ' --device ' . escapeshellarg($device) . ' --mode ' . $mode . ' --steps ' . $steps . (isset($o['cases']) ? ' --cases ' . escapeshellarg($o['cases']) : '') . ' 2>&1';
    $text = shell_exec($cmd) ?? '';
    foreach (array_reverse(explode("\n", trim($text))) as $line) if (($j = json_decode($line, true)) && isset($j['case'])) return $j;
    return ['error' => 'no result: ' . substr(trim($text), -300)];
};
$results = [];
foreach ($cases['cases'] as $i => $c) {
    if ($only && !in_array($c['name'], $only, true)) continue;
    foreach ($c['devices'] ?? ['ggml-cpu:0', 'ggml-cuda:0'] as $dev) {
        $r = ['case' => $c['name'], 'recipe_file' => $c['recipe'], 'device' => $dev];
        foreach (['class', 'recipe', 'prof'] as $mode) {
            fprintf(STDERR, "%s %s %s\n", $c['name'], $dev, $mode);
            $r[$mode] = $run($i, $dev, $mode);
            if ($mode === 'recipe' && isset($r[$mode]['error'])) break;   // (the recipe fails here: no profile of it)
        }
        $results[] = $r;
        file_put_contents("$outDir/corpus.json", json_encode($results, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES));
    }
}

// the ledger
$md = "# Corpus run\n\n| case | device | class | recipe | verdict |\n|---|---|---|---|---|\n";
$hot = [];   // "<skein op> > <ggml op> <type>" => [ns per decode step, cases, recipes]
foreach ($results as $r) {
    $c = $r['class'] ?? []; $p = $r['recipe'] ?? [];
    $verdict = isset($p['error']) ? 'FAILS: ' . $p['error'] : (isset($c['error']) ? "no class: {$c['error']}" : (($c['tokens'] ?? null) === ($p['tokens'] ?? 0) ? 'tokens agree' : 'TOKENS DIFFER ' . json_encode(array_slice($c['tokens'] ?? [], 0, 6)) . ' / ' . json_encode(array_slice($p['tokens'] ?? [], 0, 6))));
    $ms = fn($x) => isset($x['step_ms']) ? $x['step_ms'] . ' ms' : '-';
    $md .= sprintf("| %s | %s | %s | %s | %s |\n", $r['case'], $r['device'], $ms($c), $ms($p), $verdict);
    $f = $r['prof'] ?? [];
    if (!empty($f['op_times']) && ($f['op_runs'] ?? 0) > 0) {
        $named = array_map(fn($n) => strtolower(preg_replace('/(?<!^)[A-Z]/', '_$0', $n)), array_keys($p['named'] ?? []));
        foreach ($f['op_times'] as [$name, $n, $ns]) {
            $skein = strtok($name, ' ');
            $e = &$hot[$name];
            $e ??= ['ns' => 0.0, 'nodes' => 0, 'cases' => [], 'recipes' => [], 'named' => in_array($skein, $named, true) || $skein === 'matmul'];
            $e['ns'] += $ns / $f['op_total_ns'] / count($results);   // (the share of a decode step, averaged over the rows)
            $e['nodes'] += intdiv($n, $f['op_runs']);
            $e['cases'][$r['case'] . ' ' . $r['device']] = 1; $e['recipes'][$r['recipe_file']] = 1;
            unset($e);
        }
    }
}
uasort($hot, fn($a, $b) => [$a['named'], $b['ns']] <=> [$b['named'], $a['ns']]);
$md .= "\n## Where the decode time goes without a named operation or a fast path\n\n"
    . "Mean share of the decode step (of the nodes the profile lists: the 14 costliest per plan) by \"<skein op> > <ggml op> <type>\"; named = the recipe's standard-library call or a matmul. A recipe's own arithmetic that ggml runs as several nodes ranks here: a candidate for a named operation or a fused kernel (general pattern, never keyed on a recipe).\n\n"
    . "| share | nodes/step | cases | recipes | skein op > ggml op | named |\n|---|---|---|---|---|---|\n";
foreach (array_slice($hot, 0, 40, true) as $k => $e) $md .= sprintf("| %.1f%% | %d | %d | %d | %s | %s |\n", 100 * $e['ns'], $e['nodes'], count($e['cases']), count($e['recipes']), $k, $e['named'] ? 'yes' : 'no');
file_put_contents("$outDir/corpus.md", $md);
echo $md;
