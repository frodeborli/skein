--TEST--
placement (archs round 10): a captured tensor's conversion (a Q8_0 token table cast to Float32) is made by each stage that reads it, never
handed over between stages. gpt-oss-20b's decode step, its token table held on ggml-cuda for the prefill, put the cast in a stage of its own
on the GPU (2.93 GB, estimated 0) and sent the 2.32 GB Float32 table to the CPU stage that took one row of it, every token (0.13 tok/s)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip needs php-skein'); $d = Skein\backends()['ggml'] ?? []; if (!in_array('ggml-cpu:0', $d) || !in_array('ggml-cuda:0', $d)) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
error_reporting(E_ALL & ~E_NOTICE);   /* (the profile's fingerprint is not this machine's: a notice) */
putenv('SKEIN_PROFILE=' . dirname(__DIR__, 4) . '/tools/placement-skew-profile.json');   /* (with none, every operation fits the GPU) */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh, Cast, Take, Reshape, Quantized};
$V = 8192; $H = 1024;   // the table: Q8_0 8.9 MB, Float32 33.6 MB
$bytes = ''; for ($b = 0; $b < $V * $H / 32; $b++) $bytes .= pack('v', 0x2000) . pack('c*', ...array_map(fn($i) => ($i * 7 + $b) % 100 - 50, range(0, 31)));
$q = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$V, $H]);
$w2 = Buffer::fromString(str_repeat(pack('f', 0.001), $H * 16384))->view(DType::Float32, [$H, 16384]);   // 67 MB: not beside the table on the GPU
$tok = new Input('tokens', DType::Int64, [1, 2]);
// a GPU that holds the table (the tied head of another graph) and not much more
$p = new Project(backend: 'auto', numerics: 'exact', options: ['devices' => ['ggml:ggml-cuda:0' => 640 * 1048576, 'ggml:ggml-cpu:0']]);
$head = new Graph(['y' => new Tanh(new MatMul(new Input('x', DType::Float32, ['batch', $V]), new Cast($q, DType::Float32)))]);
$p->compute($head, ['x' => Buffer::fromString(str_repeat(pack('f', 0.5), 2 * $V))->view(DType::Float32, [2, $V])]);
$embed = new Graph(['y' => new Tanh(new MatMul(new Reshape(new Take(new Cast($q, DType::Float32), $tok, 0), [2, $H]), $w2))]);
$r = @$p->compute($embed, ['tokens' => Buffer::fromString(pack('q2', 1, 2))->view(DType::Int64, [1, 2])]);   /* (the warning that the product runs on the CPU) */
$y = is_array($r) ? reset($r) : $r;
$pl = $p->placement($embed);
$h = $pl['handover'];
printf("handed over per run: %s\n", $h['bytes_per_run'] < 1e6 ? 'the rows at most' : sprintf('%.1f MB', $h['bytes_per_run'] / 1e6));
printf("y: %s\n", $y->toArray()[1][16383] > 0 ? 'computed' : 'wrong');
?>
--EXPECT--
handed over per run: the rows at most
y: computed
