<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\safetensors;

use Skein\Graph;

/** the weights of a safetensors file or model directory (see Weights) */
function open(string $path): Weights
{
    return new Weights($path);
}

/**
 * The tensors of a safetensors file or model directory (sharded models by model.safetensors.index.json) as a Graph that has outputs and no inputs: `$graph->outputs['model.embed_tokens.weight']`
 * is the mapped Tensor itself (a quantised layout: its Expression). Metadata: `open($path)->metadata`. libskein's reader (Skein\load()).
 *
 * @param list<string>|null $names only these tensors (default: all)
 */
function load(string $path, ?array $names = null): Graph
{
    return \Skein\load($path, $names === null ? [] : ['names' => array_values($names)]);
}

/**
 * Writes tensors as one safetensors file (names => Tensor or Expression; Expressions are computed). The inverse of load(), for tests and for saving converted weights.
 * libskein's writer (Skein\save()).
 *
 * @param array<string, \Buffers\Tensor|\Skein\Expression> $tensors
 * @param array<string, string> $metadata
 */
function save(array $tensors, string $path, array $metadata = []): void
{
    \Skein\save($tensors, $path, ['format' => 'safetensors'] + ($metadata ? ['metadata' => $metadata] : []));   // (the format named: a path need not end in .safetensors)
}
