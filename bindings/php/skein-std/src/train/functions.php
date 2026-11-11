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
function evaluate(Graph $graph, Loader $loader, array $values = [], ?\Skein\Context $context = null): array
{
    $sum = 0.0; $n = 0; $k = 0;
    foreach ($loader->epochBatches() as $b) {
        $out = $graph->compute(array_intersect_key($values + $b->inputs, $graph->inputs), context: $context);
        $l = $out[array_search('loss', array_keys($graph->outputs), true)];
        $sum += (float)($l->buffer->device->hostAccessible ? $l : $l->to(\Buffers\CpuDevice::get()))->value;
        $n += $b->targets;
        $k++;
    }
    $mean = $n ? $sum / $n : NAN;
    return ['loss' => $mean, 'perplexity' => exp($mean), 'targets' => $n, 'batches' => $k];
}
