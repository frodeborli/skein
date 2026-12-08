--TEST--
placement (archs round 10): a cast of a block-quantised table that only takes of its rows read (a GGUF file's token embeddings) is counted as the
table as it is: the backend gathers the rows and converts those (ggml's get_rows), the converted table is never made. Counted as made, the
estimate held the Float32 table as the stage's weights under the exact numerics, and gpt-oss-20b's embedding stage on ggml-cpu:0 had 16.22 GB of
activations (7 x its 201088 x 2880 Float32 table) where the backend needed 0.62 GB
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Take, Cast, Reshape, Quantized};
$V = 32000; $H = 2048;   // Q8_0: 69.6 MB; in Float32 262 MB
$bytes = str_repeat(pack('v', 0x2000) . str_repeat("\x01", 32), $V * $H / 32);
$tab = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$V, $H]);
$tok = new Input('tokens', DType::Int64, [1, 4]);
$g = new Graph(['x' => new Reshape(new Take(new Cast($tab, DType::Float32), $tok, 0), [4, $H]) * 2.0]);
$in = ['tokens' => Buffer::fromString(pack('q4', 1, 2, 3, 4))->view(DType::Int64, [1, 4])];
$st = (new Project(backend: 'auto', numerics: 'exact', options: ['devices' => ['ggml:ggml-cpu:0']]))->placement($g, $in)['stages'];
$w = array_sum(array_column($st, 'weights')); $a = array_sum(array_column($st, 'activations'));
printf("weights: %s; activations: %s\n", $w <= strlen($bytes) ? 'the table as it is' : sprintf('%.1f MB', $w / 1e6), $a < 4 * $H * 4 * 16 ? 'the rows' : sprintf('%.1f MB', $a / 1e6));
?>
--EXPECT--
weights: the table as it is; activations: the rows
