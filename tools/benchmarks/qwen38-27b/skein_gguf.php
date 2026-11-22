<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Skein on the 27B, one measurement per process, on a ggml device (ggml-cuda:0): the GGUF, or the AWQ checkpoint (a model directory: Float16,
 * numerics 'auto', sampleK 8, as tools/bench-qwen27b.php; MTP=k in the environment: speculative decoding with k drafts, the AWQ checkpoint only):
 *   php skein_gguf.php <file.gguf | model dir> <device> decode <tokens> [maxlen]       greedy decoding of the baseline prompt: tok/s (the last three quarters), first token, ids
 *   php skein_gguf.php <file.gguf> <device> prefill <length> [chunk]       a prompt of <length> tokens fed twice (reset between), then one token: the second run's prompt tok/s and time to first token
 * The embedding row is looked up on the host (libskein's lookup-table rule, round 68: llama.cpp keeps token_embd off the GPU too; ggml-cuda has no GET_ROWS for Q4_K).
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
use Buffers\DType;
[, $file, $device, $mode, $n] = $argv + [2 => 'ggml-cuda:0', 3 => 'decode', 4 => '64'];
$n = (int)$n;
$base = json_decode(file_get_contents(__DIR__ . '/../../../docs/baselines/qwen27b-3090.tokens.json'), true, 16, JSON_THROW_ON_ERROR);
$t0 = microtime(true);
$awq = is_dir($file);
$model = Skein\models\load($file, $awq ? DType::Float16 : DType::Float32);
$tok = $awq ? Skein\tokenizers\load($file) : $model->weights->tokenizer();
$prompt = $tok->encode($base['prompt']);
$mtp = (int)(getenv('MTP') ?: 0);
$opts = $awq ? ['backend' => 'ggml', 'device' => $device] + ($mtp > 0 ? ['mtp' => $mtp] : ['sampleK' => 8])
    : ['backend' => 'ggml', 'device' => $device];
if ($po = getenv('PLAN_OPTS')) $opts = json_decode($po, true, 4, JSON_THROW_ON_ERROR) + $opts;   // plan options, e.g. PLAN_OPTS='{"awq_kernel":"off"}'
if ($mode === 'decode') {
    $gen = new Skein\models\Generator($model, (int)($argv[5] ?? ($n + 64)), $opts);
    $tLoad = microtime(true) - $t0;
    $out = []; $times = [];
    foreach ($gen->generate($prompt, $n) as $id) { $out[] = $id; $times[] = microtime(true); }
    $q = intdiv(count($times), 4);
    $first = null;
    foreach ($out as $i => $v) if ($v !== ($base['tokens'][$i] ?? null)) { $first = $i; break; }
    echo json_encode(['mode' => 'decode', 'device' => $device, 'numerics' => (array_values($gen->stats()['plans'] ?? [])[0]['policy']['numerics'] ?? null), 'mtp' => $mtp, 'acceptance' => $mtp > 0 && $gen->rounds ? round($gen->accepted / ($gen->rounds * $mtp), 3) : null, 'load_s' => round($tLoad, 2), 'first_token_s' => round($times[0] - $t0, 2),
        'tokens' => count($out), 'tok_s' => round((count($times) - 1 - $q) / ($times[count($times) - 1] - $times[$q]), 2), 'first_difference_vs_awq_baseline' => $first, 'ids' => $out]), "\n";
} else {
    $chunk = (int)($argv[5] ?? 0);
    $gen = new Skein\models\Generator($model, $n + 16, $opts + ($chunk > 1 ? ['prefillChunk' => $chunk] : []));
    $tLoad = microtime(true) - $t0;
    $long = [];
    while (count($long) < $n) array_push($long, ...$prompt, ...$base['tokens']);
    $long = array_slice($long, 0, $n);
    $runs = [];
    for ($r = 0; $r < 2; $r++) {   // the prompt through feed() (whole chunks), then the first token: the time to first token of a prompt of length + 1
        $gen->reset();
        $s = microtime(true);
        $gen->feed($long);
        $f = microtime(true);
        $gen->step($prompt[0]);
        $runs[] = [$f - $s, microtime(true) - $s];
    }
    echo json_encode(['mode' => 'prefill', 'device' => $device, 'length' => $n, 'chunk' => $chunk, 'load_s' => round($tLoad, 2), 'first_run_s' => round($runs[0][1], 3), 'ttft_s' => round($runs[1][1], 3),
        'prompt_tok_s' => round($n / $runs[1][0], 1)]), "\n";
}
