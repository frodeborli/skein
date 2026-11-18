<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Helpers for text and other sequences of token ids: the batches a language model trains on.
 */
namespace Skein\text;

use Skein\Graph;
use Skein\data\Loader;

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

/**
 * The mean loss per target and the perplexity over one epoch of $loader (a validation split: a Loader with $shuffle false): $graph has the output
 * `loss`, the SUM of the token losses of a batch (cross_entropy(..., 'sum', ignoreIndex: Loader::IGNORE)), its other inputs in $values. The sum of
 * the batches' sums divided by the number of targets that count: the exact mean whatever the padding. $project: where it runs (null: the
 * default project).
 *
 * @param array<string, \Buffers\Tensor> $values
 * @return array{loss: float, perplexity: float, targets: int, batches: int}
 */
function evaluate(Graph $graph, Loader $loader, array $values = [], ?\Skein\Project $project = null): array
{
    $sum = 0.0; $n = 0; $k = 0;
    foreach ($loader->epochBatches() as $b) {
        $out = ($project ?? \Skein\Project::default())->compute($graph, array_intersect_key($values + $b->inputs, $graph->inputs));
        $l = $out[array_search('loss', array_keys($graph->outputs), true)];
        $sum += (float)($l->buffer->device->hostAccessible ? $l : $l->to(\Buffers\CpuDevice::get()))->value;
        $n += $b->targets;
        $k++;
    }
    $mean = $n ? $sum / $n : NAN;
    return ['loss' => $mean, 'perplexity' => exp($mean), 'targets' => $n, 'batches' => $k];
}
