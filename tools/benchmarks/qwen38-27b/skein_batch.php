<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Skein on the 27B, batched decode through slot pools (the protocol of llama.cpp's batched-bench and vllm_bench.py: B sequences of a 128-token prompt,
 * 128 new tokens each): php skein_batch.php <file.gguf | model dir> <ggml device: ggml-cuda:0> <B list, e.g. 1,2,4,8> [new tokens, 128] [prompt tokens, 128]
 * One Generator with slots = the largest B; per B a warm-up round (each composition of calls compiles once), then B fibers, each a generate() of its own
 * prompt (B = 1: one generate() outside a fiber, as one sequence runs; B1_FIBER=1: in a fiber as the others). Prints per B: the aggregate tokens/s of the decode phase (from the moment every sequence has its first token: llama.cpp's TG phase), end to
 * end (prompts included), and per sequence.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
use Buffers\DType;
[, $file, $device, $bs] = $argv + [2 => 'ggml-cuda:0', 3 => '1,2,4,8'];
$new = (int)($argv[4] ?? 128); $plen = (int)($argv[5] ?? 128);
$bs = array_map('intval', explode(',', $bs));
$base = json_decode(file_get_contents(__DIR__ . '/../../../docs/baselines/qwen27b-3090.tokens.json'), true, 16, JSON_THROW_ON_ERROR);
$gguf = str_ends_with(strtolower($file), '.gguf');
$mtp = (int)getenv('MTP');   // MTP=k: one sequence by speculative decoding with the model's MTP head (B must be 1; no slots)
if ($mtp && $bs !== [1]) { fwrite(STDERR, "MTP is one sequence: B = 1\n"); exit(2); }
$model = Skein\models\load($file, $gguf ? DType::Float32 : DType::Float16, slots: $mtp ? null : max($bs), settings: ['maxBatch' => max(8, max($bs))]);   // (a model directory: Float16, its dense weights as they are)
$tok = $gguf ? $model->weights->tokenizer() : Skein\tokenizers\load($file);
$ids = array_map(fn($t) => $t % $model->vocabSize(), [...$tok->encode($base['prompt']), ...$base['tokens']]);   // (another model's vocabulary: ids within it)
$prompts = [];
for ($k = 0; $k < max($bs); $k++) {   // distinct prompts of $plen tokens: the baseline's ids rotated
    $r = array_merge(array_slice($ids, $k * 7 % count($ids)), $ids);
    $prompts[] = array_slice($r, 0, $plen);
}
$opts = $device === 'pjrt' ? ['backend' => 'pjrt'] : ['backend' => 'ggml', 'device' => $device];   // (device pjrt: the pjrt backend, SKEIN_PLUGIN_PATH its plugin)
if ($mf = getenv('MMQ_FROM')) $opts['mmq_from'] = $mf;
if ($po = getenv('PLAN_OPTS')) $opts = json_decode($po, true, 4, JSON_THROW_ON_ERROR) + $opts;   // plan options, e.g. PLAN_OPTS='{"awq_kernel":"off"}'
   // ggml-cuda: products of these weight types with this many rows or more as MMQ, e.g. MMQ_FROM=q4_K:4
if ($devs = getenv('DEVICES')) $opts = ['backend' => 'auto', 'devices' => json_decode($devs, true, 4, JSON_THROW_ON_ERROR), 'placement' => 'pipeline'];   // a pipeline: DEVICES='{"ggml:ggml-cuda:0":"20G",...}'
if ($mtp) $opts['mtp'] = $mtp;
$gen = new Skein\models\Generator($model, $plen + $new + 8 + ($mtp ? 2 * $mtp + 2 : 0), $opts);
Skein\setup_async(fn($s) => Fiber::suspend($s));
$round = function (int $b, int $n) use ($gen, $prompts) {
    $fib = $streams = $times = [];
    $t0 = microtime(true);
    if (getenv('LOCKSTEP')) {   // (round 98) LOCKSTEP=1: the sequences in step by one generateBatch() (an offline batch: no fibers), as vLLM's LLM.generate() of a list
        foreach ($gen->generateBatch(array_slice($prompts, 0, $b), $n) as $toks) { $t = microtime(true); foreach ($toks as $k => $_) $times[$k][] = $t; }
        return [$t0, $times];
    }
    if ($b === 1 && !getenv('B1_FIBER')) {   // (round 96) one sequence as its user runs it, outside a fiber: the token stays on the device, the next step queued while this one computes
        foreach ($gen->generate($prompts[0], $n) as $_) $times[0][] = microtime(true);
        return [$t0, $times];
    }
    for ($k = 0; $k < $b; $k++) {
        $p = $prompts[$k];
        $fib[$k] = new Fiber(function () use ($gen, $p, $n, $k, &$times) { foreach ($gen->generate($p, $n) as $_) $times[$k][] = microtime(true); });
        $streams[$k] = $fib[$k]->start();
    }
    while ($fib) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 600)) throw new RuntimeException('timeout');
        foreach ($r as $k => $_) { $s = $fib[$k]->resume(); if ($fib[$k]->isTerminated()) unset($fib[$k], $streams[$k]); else $streams[$k] = $s; }
    }
    return [$t0, $times];
};
foreach ($bs as $b) {
    if ($mtp) $gen->reset();
    $round($b, 4);   // warm-up: the prefill and the decode compositions of $b calls compile
    if ($mtp) $gen->reset();
    [$t0, $times] = $round($b, $new);
    $start = max(array_map(fn($t) => $t[0], $times));
    $end = max(array_map(fn($t) => end($t), $times));
    $dec = 0;
    foreach ($times as $t) foreach ($t as $x) if ($x > $start) $dec++;
    $st = $gen->stats()['batching'];
    if ($mtp) { echo json_encode(['B' => 1, 'mtp' => $mtp, 'device' => $device, 'decode_tok_s' => round($dec / ($end - $start), 1), 'end_to_end_tok_s' => round($new / ($end - $t0), 1), 'acceptance' => $gen->rounds ? round($gen->accepted / ($gen->rounds * $mtp), 3) : null]), "\n"; continue; }
    echo json_encode(['B' => $b, 'device' => $device, 'decode_tok_s' => round($dec / ($end - $start), 1), 'end_to_end_tok_s' => round($b * $new / ($end - $t0), 1),
        'per_sequence_tok_s' => round($dec / $b / ($end - $start), 1), 'coalesced_runs' => $st['coalesced_runs'], 'coalesced_calls' => $st['coalesced_calls']]
        + (isset($gen->stats()['pipeline']) ? ['stages' => array_map(fn($s) => $s['device'] . ' ' . $s['passes'] . '/' . $s['rows'], $gen->stats()['pipeline']['stages'])] : [])), "\n";
}
