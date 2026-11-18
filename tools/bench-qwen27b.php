<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * One measurement of the Qwen3.5-27B baseline (docs/baselines/qwen27b-3090.md), in its own process:
 *   php tools/bench-qwen27b.php <model dir> <k> [tokens=256] [maxlen=512] [options json]
 * k = 0: plain greedy decoding (sampleK 8); k > 0: speculative decoding with the MTP head, k drafts a round. On ggml (SKEIN_DEVICE, default
 * ggml-cuda:0), numerics 'auto' (the AWQ products: Q4_1 under 'mixed').
 * Prints one JSON line: tok/s (steady: the last three quarters), first token (s, from the Generator's construction), the tokens' agreement with
 * the baseline (identical, or greedy_agrees(): a difference only where the two best logits of the baseline are within two Float16 steps).
 * Needs SKEIN_STD (the skein-std package with its vendor/) and the ggml plugin.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../bindings/php/skein-std') . '/vendor/autoload.php';

[, $dir, $k] = $argv + [1 => null, 2 => '0'];
$n = (int)($argv[3] ?? 256);
$maxLen = (int)($argv[4] ?? 512);
$extra = json_decode($argv[5] ?? '{}', true, 16, JSON_THROW_ON_ERROR);
if ($dir === null) { fwrite(STDERR, "usage: php bench-qwen27b.php <model dir> <k> [tokens] [maxlen] [options json]\n"); exit(2); }
$base = json_decode(file_get_contents(__DIR__ . '/../docs/baselines/qwen27b-3090.tokens.json'), true, 16, JSON_THROW_ON_ERROR);
$k = (int)$k;
$t0 = microtime(true);
$model = Skein\models\load($dir, Buffers\DType::Float16);
$tok = Skein\tokenizers\load($dir);
$opts = ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cuda:0'] + ($k > 0 ? ['mtp' => $k] : ['sampleK' => 8]);
$gen = new Skein\models\Generator($model, $maxLen, $extra + $opts);
$out = []; $times = [];
foreach ($gen->generate($tok->encode($base['prompt']), $n) as $id) { $out[] = $id; $times[] = microtime(true); }
$q = (int)(count($times) / 4);
$want = array_slice($base['tokens'], 0, count($out));
$why = Skein\models\internal\greedy_agrees($out, $want, $base['gaps'], $base['tops'], Buffers\DType::Float16);
$first = null;
foreach ($out as $i => $v) if ($v !== ($want[$i] ?? null)) { $first = $i; break; }
echo json_encode([
    'k' => $k,
    'tok_s' => round((count($times) - 1 - $q) / ($times[count($times) - 1] - $times[$q]), 2),
    'first_token_s' => round($times[0] - $t0, 2),
    'tokens' => count($out),
    'identical' => $out === $want,
    'first_difference' => $first,
    'greedy_agrees' => $why === null ? true : $why,
    'acceptance' => $k > 0 && $gen->rounds ? round($gen->accepted / ($gen->rounds * $k), 3) : null,
]), "\n";
exit($why === null ? 0 : 1);
