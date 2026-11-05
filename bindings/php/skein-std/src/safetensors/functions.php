<?php
namespace Skein\safetensors;

use Skein\Graph;

/** the weights of a safetensors file or model directory (see Weights) */
function open(string $path): Weights
{
    return new Weights($path);
}

/**
 * The tensors of a safetensors file or model directory (sharded models by model.safetensors.index.json) as a Graph that has outputs and no inputs: `$graph->outputs['model.embed_tokens.weight']`
 * is the mapped Tensor itself. Metadata: `open($path)->metadata`.
 *
 * @param list<string>|null $names only these tensors (default: all)
 */
function load(string $path, ?array $names = null): Graph
{
    $w = new Weights($path);
    $out = [];
    foreach ($names ?? $w->names() as $n) {
        $out[$n] = $w->get($n);
    }
    return new Graph($out);
}

/**
 * Writes tensors as one safetensors file (host Tensors; names => Tensor). The inverse of load(), for tests and for saving converted weights.
 *
 * @param array<string, \Buffers\Tensor> $tensors
 * @param array<string, string> $metadata
 */
function save(string $path, array $tensors, array $metadata = []): void
{
    $names = ['Float64' => 'F64', 'Float32' => 'F32', 'Float16' => 'F16', 'BFloat16' => 'BF16', 'Int64' => 'I64', 'Int32' => 'I32', 'Int16' => 'I16', 'Int8' => 'I8',
        'UInt64' => 'U64', 'UInt32' => 'U32', 'UInt16' => 'U16', 'UInt8' => 'U8', 'Bool' => 'BOOL', 'Float8E4M3FN' => 'F8_E4M3', 'Float8E5M2' => 'F8_E5M2'];
    $header = $metadata ? ['__metadata__' => $metadata] : [];
    $offset = 0;
    $blobs = [];
    foreach ($tensors as $name => $t) {
        $bytes = \Skein\contiguous($t)->compute()->buffer->toString();
        $n = $names[$t->dtype->name] ?? throw new \InvalidArgumentException("save(): $name has the dtype {$t->dtype->name}, which safetensors has no name for");
        $header[$name] = ['dtype' => $n, 'shape' => $t->shape->toArray(), 'data_offsets' => [$offset, $offset + strlen($bytes)]];
        $offset += strlen($bytes);
        $blobs[] = $bytes;
    }
    $json = json_encode($header, JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES);
    $json .= str_repeat(' ', (8 - strlen($json) % 8) % 8);
    file_put_contents($path, pack('P', strlen($json)) . $json . implode('', $blobs));
}
