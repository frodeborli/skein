--TEST--
Round 56's misuse findings (tools/fuzz/misuse.php) on the reference backend: computeInto() destinations checked, unknown backends refused, budgets parsed, attention() of 0 key heads, and the loaders treating files as untrusted input (safetensors offsets, shapes and sizes, npy headers, shard indexes, model directories, a file rewritten in place)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Attention, BroadcastTo, Exp, Neg};
$bad = [];
function refuses(string $what, callable $f): void
{
    global $bad;
    try { $f(); $bad[] = "$what: no exception"; }
    catch (Throwable $e) { if ($e instanceof ArgumentCountError || $e instanceof TypeError && !str_contains($e->getMessage(), 'Skein')) $bad[] = "$what: " . get_class($e) . ': ' . $e->getMessage(); }
}
$x23 = fn() => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
$ref = new Skein\Project(backend: 'reference');
$g = new Graph([new Exp(new Input('x', DType::Float32, [2, 3]))]);
/* computeInto(): a destination of another shape or dtype, or read-only (round 56: written, or accepted) */
refuses('computeInto() of the wrong shape', fn() => $ref->computeInto($g, [Buffer::fromString(str_repeat("\0", 16))->view(DType::Float32, [4])], ['x' => $x23()]));
refuses('computeInto() of the wrong dtype', fn() => $ref->computeInto($g, [Buffer::fromString(str_repeat("\0", 48))->view(DType::Float64, [2, 3])], ['x' => $x23()]));
$ro = Buffer::fromString(str_repeat("\0", 24), false);
refuses('computeInto() of a read-only destination', fn() => $ref->computeInto($g, [$ro->view(DType::Float32, [2, 3])], ['x' => $x23()]));
if ($ro->toString() !== str_repeat("\0", 24)) $bad[] = 'a read-only destination was written';
/* unknown backends and devices, budgets */
refuses("eager('nope')", fn() => Skein\eager('nope'));
refuses("setBudget(device, 'banana')", fn() => (new Skein\Project())->setBudget('ggml-cuda:0', 'banana'));
refuses("setBudget(device, '99999999999999999999G')", fn() => (new Skein\Project())->setBudget('ggml-cuda:0', '99999999999999999999G'));
/* a value larger than the machine's memory: refused before it is allocated (macOS gave the calloc(), and the run crashed) */
refuses('a broadcast to 2^41 elements', fn() => $ref->compute(new Graph([new Neg(new BroadcastTo(new Input('s', DType::Float32, []), [1 << 20, 1 << 21]))]), ['s' => Buffer::fromString(pack('g', 1.5))->view(DType::Float32, [])]));
/* attention() of 0 key heads: a division by zero in its decomposition (SIGFPE) */
$q = new Input('q', DType::Float32, [1, 2, 4, 16]); $k = new Input('k', DType::Float32, [1, 0, 4, 16]);
refuses('attention() of 0 key heads', fn() => $ref->compute(new Graph([new Attention($q, $k, $k, causal: true)]), ['q' => Buffer::fromString(str_repeat("\0", 512))->view(DType::Float32, [1, 2, 4, 16]), 'k' => Buffer::fromString('')->view(DType::Float32, [1, 0, 4, 16])]));

/* files */
$dir = sys_get_temp_dir() . '/skein-r56-' . getmypid();
@mkdir($dir);
$n = 0;
$file = function (string $bytes, string $ext) use ($dir, &$n) { $p = "$dir/f" . (++$n) . ".$ext"; file_put_contents($p, $bytes); return $p; };
$st = fn(array $hdr, string $data = '') => pack('P', strlen($j = json_encode($hdr))) . $j . $data;
$f32 = pack('g*', ...range(1, 24));
$one = fn(array $over) => $st(array_replace(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]], $over), $f32);
$cases = [
    'a header length of 2^63' => pack('P', PHP_INT_MAX) . '{}',
    'a header length past the file' => pack('P', 1000) . '{}',
    'offsets past the file' => $one(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96000]]]),
    'offsets reversed' => $one(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [96, 0]]]),
    'offsets of 2^63 - 1' => $one(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [PHP_INT_MAX - 10, PHP_INT_MAX]]]),
    'a shape larger than its bytes' => $one(['a' => ['dtype' => 'F32', 'shape' => [40, 6], 'data_offsets' => [0, 96]]]),
    'a shape whose bytes overflow' => $one(['a' => ['dtype' => 'F32', 'shape' => [1 << 62, 8], 'data_offsets' => [0, 96]]]),
    'a negative dimension' => $one(['a' => ['dtype' => 'F32', 'shape' => [-4, -6], 'data_offsets' => [0, 96]]]),
    'fractional offsets' => $one(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0.5, 96.5]]]),
    'two tensors overlapping' => $one(['b' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]]),
    '__metadata__ not of strings' => $one(['__metadata__' => ['x' => [1, 2]]]),
];
foreach ($cases as $what => $bytes) refuses("safetensors: $what", fn() => Skein\load($file($bytes, 'safetensors')));
refuses('npy: a shape whose element count overflows', fn() => Skein\load($file("\x93NUMPY\x01\x00" . pack('v', 118) . str_pad("{'descr': '<f4', 'fortran_order': False, 'shape': (4611686018427387904, 4611686018427387904), }", 117) . "\n" . $f32, 'npy')));
refuses('npy: a dimension beyond 2^63', fn() => Skein\load($file("\x93NUMPY\x01\x00" . pack('v', 118) . str_pad("{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999999,), }", 117) . "\n" . $f32, 'npy')));
/* a shard index naming a file outside its directory, or a tensor that is not in its file; a model directory with a config.json that is empty */
@mkdir("$dir/shards");
file_put_contents("$dir/shards/model-00001-of-00001.safetensors", $one([]));
foreach (['../f1.safetensors' => 'a file outside its directory', 'model-00001-of-00001.safetensors' => null] as $to => $what) {
    file_put_contents("$dir/shards/model.safetensors.index.json", json_encode(['weight_map' => ['a' => $to, 'z' => 'model-00001-of-00001.safetensors']]));
    refuses('a shard index: ' . ($what ?? 'a tensor not in its file'), fn() => Skein\load("$dir/shards"));
}
@mkdir("$dir/model");
file_put_contents("$dir/model/model.safetensors", $one([]));
file_put_contents("$dir/model/config.json", '');
refuses('a model directory with an empty config.json', fn() => Skein\load("$dir/model"));
/* a file rewritten in place (the same size, other values) is read again, not taken from the cache */
$p = $file($one([]), 'safetensors');
$v1 = Skein\load($p);
file_put_contents($p, $st(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]], pack('g*', ...range(101, 124))));
$v2 = Skein\load($p);
$val = fn(Graph $l) => $ref->compute($l, [])[0]->toArray()[0][0];
if (($a = $val($v1)) !== 1.0 || ($b = $val($v2)) !== 101.0) $bad[] = "a file rewritten in place: $a, $b";
exec('rm -rf ' . escapeshellarg($dir));
echo $bad ? implode("\n", $bad) . "\n" : "every misuse refused\n";
?>
--EXPECT--
every misuse refused
