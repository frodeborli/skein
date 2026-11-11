<?php
/**
 * Skein on the GGUF (ggml backend): php skein_gguf.php <file.gguf> <device> [tokens=64] [maxlen=1280] [prefill lengths, comma separated]
 * Prints JSON lines: load time, greedy tokens of the baseline prompt and decode tok/s; then per prefill length the time of one prefill() chunk.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
use Buffers\DType;
[, $file, $device] = $argv + [1 => null, 2 => 'ggml-cuda:0'];
$n = (int)($argv[3] ?? 64);
$maxLen = (int)($argv[4] ?? 1280);
$base = json_decode(file_get_contents(__DIR__ . '/../../../docs/baselines/qwen27b-3090.tokens.json'), true, 16, JSON_THROW_ON_ERROR);
$t0 = microtime(true);
$model = Skein\models\load($file, DType::Float32);
$tok = $model->weights->tokenizer();
$gen = new Skein\models\Generator($model, $maxLen, ['backend' => 'ggml', 'device' => $device, 'embedInGraph' => (bool)(getenv('EMBED_IN_GRAPH') ?: false)]);
$out = []; $times = [];
foreach ($gen->generate($tok->encode($base['prompt']), $n) as $id) { $out[] = $id; $times[] = microtime(true); }
$q = intdiv(count($times), 4);
$first = null;
foreach ($out as $i => $v) if ($v !== ($base['tokens'][$i] ?? null)) { $first = $i; break; }
echo json_encode(['device' => $device, 'numerics' => $model->resolvedNumerics(), 'first_token_s' => round($times[0] - $t0, 2), 'tokens' => count($out),
    'tok_s' => round((count($times) - 1 - $q) / ($times[count($times) - 1] - $times[$q]), 2), 'first_difference_vs_awq_baseline' => $first, 'ids' => $out]), "\n";
