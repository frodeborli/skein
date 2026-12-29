<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Data-parallel training on a mesh of devices (SPMD): the tiny Llama of tests/data (or <model dir>), Parameters + AdamW, a batch of B sequences split over the
 * devices by rows (shard() of the tokens and targets), the parameters whole on every device (XLA's partitioner all-reduces their gradients). Runs the same steps
 * on one device and on the mesh and prints both loss curves' largest difference.
 * Run: SKEIN_PJRT_PLUGIN=libpjrt_cpu.so SKEIN_PJRT_CPU_DEVICES=4 php -d extension=... dp_train.php [model dir] [mesh: 4] [steps: 20] [batch: 8] [T: 16]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\train\{AdamW, Parameters};

use Skein\{CrossEntropy, Shard};
$dir = ($argv[1] ?? '') ?: __DIR__ . '/../data/llama-tiny';
$mesh = $argv[2] ?? '4';
$steps = (int)($argv[3] ?? 20); $B = (int)($argv[4] ?? 8); $T = (int)($argv[5] ?? 16);
$dev = Skein\backends()['pjrt'][0] ?? throw new RuntimeException('no PJRT plugin (SKEIN_PJRT_PLUGIN)');
mt_srand(11);
$V = Skein\models\internal\config($dir)['vocab_size'];
$data = [];
$batches = [];   /* two batches, alternately (the loss falls as the model learns them) */
for ($k = 0; $k < 2; $k++) $batches[] = array_map(fn() => array_map(fn() => mt_rand(0, $V - 1), range(0, $T)), range(1, $B));
for ($s = 0; $s < $steps; $s++) $data[] = $batches[$s % 2];
$i64 = fn(array $rows) => Buffer::fromString(pack('q*', ...array_merge(...$rows)))->view(DType::Int64, [count($rows), count($rows[0])]);

$run = function (?string $mesh) use ($dir, $steps, $B, $T, $data, $i64, $dev) {
    $P = new Parameters($dir);
    $m = Skein\models\load($dir, weights: $P);
    $tok = new Input('tokens', DType::Int64, [$B, $T]); $tgt = new Input('targets', DType::Int64, [$B, $T]);
    $loss = new CrossEntropy($m->forward($T, $B)->outputs['logits'], $tgt);
    if ($mesh) $loss = $loss->withInputs(['tokens' => new Shard($tok, [0, null]), 'targets' => new Shard($tgt, [0, null])]);   /* the batch split by rows */
    $opt = new AdamW(1e-2);
    $opt->project = $pr = new Skein\Project(backend: 'pjrt', options: ['device' => $dev] + ($mesh ? ['mesh' => $mesh] : []));
    $g = $opt->graph($loss, $P->inputs);
    $vals = $P->values; $st = $opt->state($vals);
    $l = []; $t0 = microtime(true);
    foreach ($data as $s => $rows) {
        $l[] = $opt->step($g, $vals, $st, $s + 1, ['tokens' => $i64(array_map(fn($r) => array_slice($r, 0, $T), $rows)), 'targets' => $i64(array_map(fn($r) => array_slice($r, 1), $rows))])->value;
    }
    return [$l, microtime(true) - $t0, $pr->stats($g)['plans'][0]['backend_info']['partitions'] ?? 1];
};
[$one, $t1] = $run(null);
[$dp, $t2, $parts] = $run($mesh);
$d = max(array_map(fn($a, $b) => abs($a - $b), $one, $dp));
printf("one device: loss %.6f -> %.6f (%.1f s)\nmesh %s (%d partitions): loss %.6f -> %.6f (%.1f s)\nlargest difference of the %d losses: %.3g\n", $one[0], end($one), $t1, $mesh, $parts, $dp[0], end($dp), $t2, $steps, $d);
