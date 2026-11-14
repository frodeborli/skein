<?php
namespace Skein\train;

use Skein\Graph;
use Skein\data\Loader;

/**
 * The mean loss per target and the perplexity over one epoch of $loader (a validation split: a Loader with $shuffle false): $graph has the output
 * `loss`, the SUM of the token losses of a batch (cross_entropy(..., 'sum', ignoreIndex: Loader::IGNORE)), its other inputs in $values. The sum of
 * the batches' sums divided by the number of targets that count: the exact mean whatever the padding.
 *
 * @param array<string, \Buffers\Tensor> $values
 * @return array{loss: float, perplexity: float, targets: int, batches: int}
 */
function evaluate(Graph $graph, Loader $loader, array $values = []): array
{
    $sum = 0.0; $n = 0; $k = 0;
    foreach ($loader->epochBatches() as $b) {
        $out = $graph->compute(array_intersect_key($values + $b->inputs, $graph->inputs));
        $l = $out[array_search('loss', array_keys($graph->outputs), true)];
        $sum += (float)($l->buffer->device->hostAccessible ? $l : $l->to(\Buffers\CpuDevice::get()))->value;
        $n += $b->targets;
        $k++;
    }
    $mean = $n ? $sum / $n : NAN;
    return ['loss' => $mean, 'perplexity' => exp($mean), 'targets' => $n, 'batches' => $k];
}

/**
 * The speed of products in Float32, Float16 and BFloat16 on a target: GFLOP/s of a 512 x 512 x 512 product (the median of 5 runs after one to
 * warm up), null where the target cannot run it or gives a wrong result (more than 1% from the Float32 product). Measured, so it holds for any
 * device: an older GPU without BFloat16 or with slow Float16 shows it here, not through its name.
 *
 * @param array $options the backend's options (['device' => 'ggml-cuda:0'])
 * @return array{Float32: ?float, Float16: ?float, BFloat16: ?float}
 */
function product_speeds(string $backend, array $options = []): array
{
    $n = 512;
    $v = [];
    for ($i = 0; $i < $n * $n; $i++) $v[] = sin($i * 0.37) * 0.5;
    $a32 = \Buffers\Buffer::fromString(pack('g*', ...$v))->view(\Buffers\DType::Float32, [$n, $n]);
    $want = null;
    $out = [];
    foreach (['Float32', 'Float16', 'BFloat16'] as $name) {
        $dt = constant(\Buffers\DType::class . "::$name");
        try {
            $x = new \Skein\Input('a', $dt, [$n, $n]);
            $g = (new Graph(['p' => \Skein\cast(\Skein\matmul($x, $x), \Buffers\DType::Float32)]))->withBackend($backend, $options);
            $a = $a32->convert($dt);
            $r = $g->compute(['a' => $a])[0];
            $times = [];
            for ($k = 0; $k < 5; $k++) { $t0 = hrtime(true); $g->compute(['a' => $a]); $times[] = hrtime(true) - $t0; }
            sort($times);
            $host = $r->buffer->device->hostAccessible ? $r : $r->to(\Buffers\CpuDevice::get());
            $vals = array_values(unpack('g*', $host->buffer->toString()));
            if ($want === null) $want = $vals;
            $d = 0.0; $m = 0.0;
            foreach ($want as $i => $w) { $d = max($d, abs($vals[$i] - $w)); $m = max($m, abs($w)); }
            $out[$name] = $d <= 0.01 * $m ? 2.0 * $n ** 3 / $times[2] : null;   /* (FLOP per ns = GFLOP/s) */
        } catch (\Throwable) {
            $out[$name] = null;
        }
    }
    return $out;
}

/**
 * The dtype to train in on a target, and the loss scaler it needs: BFloat16 where its products are at least 1.3 times as fast as Float32's
 * (Float32's range: no loss scaling), else Float16 with dynamic loss scaling (LossScaler) where those are, else Float32. The master weights
 * stay Float32 (Parameters): load the model in the dtype returned (models\load($dir, $dtype, weights: $params)).
 *
 * @param ?array $speeds product_speeds()'s result (null: measured now); pass one to decide for a device that is not present
 * @return array{dtype: \Buffers\DType, loss_scaler: ?LossScaler, speeds: array}
 */
function training_precision(string $backend, array $options = [], ?array $speeds = null): array
{
    $s = $speeds ?? product_speeds($backend, $options);
    $f32 = $s['Float32'] ?? null;
    $fast = fn(?float $x) => $x !== null && ($f32 === null || $x >= 1.3 * $f32);
    if ($fast($s['BFloat16'] ?? null)) return ['dtype' => \Buffers\DType::BFloat16, 'loss_scaler' => null, 'speeds' => $s];
    if ($fast($s['Float16'] ?? null)) return ['dtype' => \Buffers\DType::Float16, 'loss_scaler' => new LossScaler(), 'speeds' => $s];
    return ['dtype' => \Buffers\DType::Float32, 'loss_scaler' => null, 'speeds' => $s];
}

/**
 * A batch for next-token prediction from a sequence of token ids: 'tokens' all but the last, 'targets' all but the first (the token that follows
 * each input token). $tokens: a list of ints, a list of equally long lists (a batch of rows), or an Int64 Tensor [T] or [B, T].
 *
 * @return array{tokens: \Buffers\Tensor, targets: \Buffers\Tensor}
 */
function next_token_batch(array|\Buffers\Tensor $tokens): array
{
    $rows = $tokens instanceof \Buffers\Tensor ? $tokens->jsonSerialize() : $tokens;
    $one = !is_array($rows[0] ?? null);
    if ($one) $rows = [$rows];
    $in = $out = [];
    foreach ($rows as $r) { $in = [...$in, ...array_slice($r, 0, -1)]; $out = [...$out, ...array_slice($r, 1)]; }
    $shape = $one ? [count($rows[0]) - 1] : [count($rows), count($rows[0]) - 1];
    $t = fn(array $v) => \Buffers\Buffer::fromString(pack('q*', ...$v))->view(\Buffers\DType::Int64, $shape);
    return ['tokens' => $t($in), 'targets' => $t($out)];
}
