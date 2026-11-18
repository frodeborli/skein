<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Skein's decoder graph of the AWQ 27B on pjrt (XLA, CUDA): php skein_pjrt_prefill.php <model dir> <length> — one chunk of <length> tokens through
 * Qwen3_5::decoder(), twice; prints the compile-and-run time and the second run's tok/s, or the error (does it fit in 24 GB).
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
use Buffers\{Buffer, DType};
[, $dir, $n] = $argv + [2 => '512'];
$n = (int)$n;
$model = Skein\models\load($dir, DType::Float16);
$g = $model->decoder($n + 16);
$p = new Skein\Project(backend: 'pjrt');
$inputs = ['position' => Buffer::fromString(pack('q', 0))->view(DType::Int64, [1]), 'tokens' => Buffer::fromString(pack('q*', ...array_map(fn($i) => 1000 + $i % 5000, range(0, $n - 1))))->view(DType::Int64, [$n])]
    + $model->newState($n + 16);
foreach ([0, 1] as $r) {
    $s = microtime(true);
    $out = $p->compute($g, $inputs);
    $t[$r] = microtime(true) - $s;
}
echo json_encode(['contender' => 'skein-pjrt-prefill', 'length' => $n, 'first_s' => round($t[0], 2), 'second_s' => round($t[1], 3), 'prompt_tok_s' => round($n / $t[1], 1)]), "\n";
