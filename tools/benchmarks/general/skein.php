<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Skein on any model, with its default options (the plain model classes and the Generator), on one ggml device (SKEIN_DEVICE, default ggml-cuda:0):
 *   php skein.php batch <model> <prompts.json> <B list, e.g. 1,4,8> [new tokens, 128]   per B: B sequences of their own 128-token prompt, 128 new tokens each,
 *        each a generate() in a fiber (B = 1: outside one), after a warm-up round: the aggregate tokens/s of the decode phase (from the moment every sequence has its first token)
 *   php skein.php prefill <model> <prompts.json> <512 | 4096>   the prompt fed, then one token, five times (reset between; PREFILL_RUNS=n: n times):
 *        prompt_tok_s is the mean of the warm runs, as llama-bench measures it (it warms up first). The first run compiles (first_run_s, the
 *        cold figure) and the second captures the run's CUDA graph (second_run_s), so the warm runs are the third on (with 2 runs: the second)
 *   php skein.php greedy <model> <prompts.json> [new tokens, 128]   the greedy tokens of each of the eight greedy prompts
 * SKEIN_PROJECT='cuda:0=6500M, cuda:1=6500M' loads the model into a project of those devices (each at most its budget), on the first of them;
 * SKEIN_DEVICES='ggml:ggml-cuda:0,ggml:ggml-cuda:1' places the Generator over those targets (the Generator option devices, no timing trial).
 * <model>: a GGUF file (Float32 activations, its own block formats, dense Float16/BFloat16 weights held as they are) or a model directory, its dense weights held in the checkpoint's dtype (bfloat16:
 * BFloat16; a 4-bit checkpoint: Float16, its scales' dtype). PLAN_OPTS='{"...": ...}' adds plan options (the specialised kernels switched off).
 * EXPLAIN=1: the explanation of the step graph's placement (Project::explain()) on stderr at the end.
 * BATCH_STATS=1 (batch): after each B, the dynamic batching's measures (Project::stats(): busy and idle shares, pass times, the callers' turnaround) on stderr.
 * prompts.json: prompts.py's (the model's own tokenizer's ids).
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
use Buffers\DType;
[, $mode, $file, $pf] = $argv;
$P = json_decode(file_get_contents($pf), true, 8, JSON_THROW_ON_ERROR);
$device = getenv('SKEIN_DEVICE') ?: 'ggml-cuda:0';
$opts = ['backend' => 'ggml', 'device' => $device];
$project = null;
if ($pd = getenv('SKEIN_PROJECT')) { $project = new Skein\Project($pd); $opts = []; }   // a project's devices string ('cuda:0=6500M, cuda:1=6500M'): its budgets, the first device
if ($ds = getenv('SKEIN_DEVICES')) $opts = ['backend' => 'auto', 'devices' => explode(',', $ds), 'measure' => false];   // the Generator placed over these targets (in the project's budgets)
if ($po = getenv('PLAN_OPTS')) $opts = json_decode($po, true, 4, JSON_THROW_ON_ERROR) + $opts;
$dtype = DType::Float32;
if (!is_dir($file)) {   // (a GGUF of dense Float16 or BFloat16 weights, general.file_type 1 or 32: held as they are, as llama.cpp holds them; load()'s Float32 would double them)
    $dtype = match ((new Skein\gguf\GgufFile($file))->metadata['general.file_type'] ?? 0) { 1 => DType::Float16, 32 => DType::BFloat16, default => DType::Float32 };
} else {
    $c = json_decode(file_get_contents("$file/config.json"), true, 64, JSON_THROW_ON_ERROR);
    $dtype = isset($c['quantization_config']) ? DType::Float16 : (($c['torch_dtype'] ?? $c['dtype'] ?? '') === 'bfloat16' ? DType::BFloat16 : DType::Float16);
}
$t0 = microtime(true);
if ($mode === 'batch') {
    $bs = array_map('intval', explode(',', $argv[4])); $new = (int)($argv[5] ?? 128);
    $model = Skein\models\load($file, $dtype, slots: max($bs), project: $project, settings: ['maxBatch' => max(8, max($bs))]);
    $gen = new Skein\models\Generator($model, 128 + $new + 8, $opts);
    Skein\setup_async(fn($s) => Fiber::suspend($s));
    $round = function (int $b, int $n) use ($gen, $P) {
        $times = $fib = $streams = [];
        if ($b === 1) { foreach ($gen->generate($P['decode'][0], $n) as $_) $times[0][] = microtime(true); return $times; }
        for ($k = 0; $k < $b; $k++) {
            $p = $P['decode'][$k];
            $fib[$k] = new Fiber(function () use ($gen, $p, $n, $k, &$times) { foreach ($gen->generate($p, $n) as $_) $times[$k][] = microtime(true); });
            $streams[$k] = $fib[$k]->start();
        }
        while ($fib) {
            $r = $streams; $w = $e = null;
            if (!stream_select($r, $w, $e, 600)) throw new RuntimeException('timeout');
            foreach ($r as $k => $_) { $s = $fib[$k]->resume(); if ($fib[$k]->isTerminated()) unset($fib[$k], $streams[$k]); else $streams[$k] = $s; }
        }
        return $times;
    };
    foreach ($bs as $b) {
        $round($b, 4);   // warm-up: the compositions of $b calls compile
        $times = $round($b, $new);
        $start = max(array_map(fn($t) => $t[0], $times)); $end = max(array_map(fn($t) => end($t), $times));
        $dec = 0;
        foreach ($times as $t) foreach ($t as $x) if ($x > $start) $dec++;
        echo json_encode(['contender' => 'skein', 'B' => $b, 'decode_tok_s' => round($dec / ($end - $start), 1), 'per_sequence_tok_s' => round($dec / $b / ($end - $start), 1)]), "\n";
        if (getenv('BATCH_STATS')) {   // (BATCH_STATS=1: the dynamic batching's measures since the start, Project::stats(): the device's busy and idle shares, the pass times, the callers' turnaround)
            $find = function ($a) use (&$find) { if (!is_array($a)) return null; if (isset($a['turnaround_ms'])) return $a; foreach ($a as $v) if ($r = $find($v)) return $r; return null; };
            fwrite(STDERR, json_encode(['B' => $b] + ($find($gen->stats()) ?? [])) . "\n");
        }
    }
} elseif ($mode === 'prefill') {
    $n = (int)$argv[4]; $p = $P["p$n"];
    $model = Skein\models\load($file, $dtype, project: $project);
    $gen = new Skein\models\Generator($model, $n + 16, $opts);
    $runs = [];
    $nr = max(2, (int)(getenv('PREFILL_RUNS') ?: 5));   // (PREFILL_RUNS=n: n runs, for a profile's difference of two counts)
    for ($r = 0; $r < $nr; $r++) {
        $gen->reset();
        $s = microtime(true); foreach ($gen->generate($p, 1) as $_) {} $runs[] = microtime(true) - $s;   // (the prompt to its first token: round 101)
    }
    $warm = $nr > 2 ? array_sum(array_slice($runs, 2)) / ($nr - 2) : $runs[1];
    echo json_encode(['contender' => 'skein', 'prefill' => $n, 'prompt_tok_s' => round($n / $warm, 1), 'ttft_s' => round($warm, 4), 'first_run_s' => round($runs[0], 3), 'second_run_s' => round($runs[1], 4), 'warm_runs' => max(1, $nr - 2)]), "\n";
} elseif ($mode === 'greedy') {
    $new = (int)($argv[4] ?? 128);
    $model = Skein\models\load($file, $dtype, recipe: getenv("SKEIN_RECIPE") ?: null, project: $project);
    $gen = new Skein\models\Generator($model, max(array_map('count', $P['greedy'])) + $new + 8, $opts);
    foreach ($P['greedy'] as $k => $p) {
        $gen->reset(); $out = [];
        foreach ($gen->generate($p, $new) as $id) $out[] = $id;
        echo json_encode(['prompt' => $k, 'tokens' => $out]), "\n";
    }
} else { fwrite(STDERR, "usage: php skein.php batch|prefill|greedy <model> <prompts.json> ...\n"); exit(2); }
if (getenv('EXPLAIN') && isset($gen)) fwrite(STDERR, ($project ?? Skein\Project::default())->explain($gen->graph()) . "\n");   // (EXPLAIN=1: where the step graph ran and why, on stderr)
