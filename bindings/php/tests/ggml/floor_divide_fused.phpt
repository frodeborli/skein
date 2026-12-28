--TEST--
ggml-cuda (compiler 4): floor_divide, remainder and fmod of floats are fused into generated kernels (the generator's sk_fdiv), a group of one too, as the reference backend computes them: negative values, values on an integer, zeros, infinities and NaN; skein-std's Floor (floor_divide(x, 1) where x is finite) and an unpacking of byte bits as the chess model writes it (floor(v 2^-i) - 2 floor(v 2^-(i+1))). Left to ggml's lowering, each was about 20 operations over the value (40 to 110 computing nodes here; SkeinApp's chess step: 2.3 ms); now a generated kernel and at most 12 computing nodes in all. ggml's fmod also differed from the reference at 8 of these values (open: its lowering)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{Cast, Floor, FloorDivide, Fmod, Gelu, Graph, Input, MatMul, Remainder, Reshape};
$n = 4096;
$vals = [];
for ($i = 0; $i < $n; $i++) $vals[] = match ($i % 16) { 0 => INF, 1 => -INF, 2 => NAN, 3 => 0.0, 4 => -0.0, 5 => (float)($i % 7 - 3), default => sin($i * 0.37) * 50 };
$x = new Input('x', DType::Float32, [64, 64]);
$in = ['x' => Buffer::fromString(pack('g*', ...$vals))->view(DType::Float32, [64, 64])];
$bytes = new Input('b', DType::UInt8, [64, 105]);
$bin = ['b' => Buffer::fromString(implode('', array_map(fn($i) => chr(($i * 37 + 11) % 256), range(0, 64 * 105 - 1))))->view(DType::UInt8, [64, 105])];
$unit = fn(int $first) => Buffer::fromString(pack('g*', ...array_map(fn($i) => 2.0 ** -($i + $first), range(0, 7))))->view(DType::Float32, [8]);
$v = new Reshape(new Cast($bytes, DType::Float32), [64, 105, 1]);
/* (each graph with a named operation reading its result, z: a graph of primitives only is not fused on one device, graph.cpp prog_for();
 * a model's is. Read, the result is no kernel result held to the end; read through a product, the kernel is the result's alone) */
$w = fn(int $n) => Buffer::fromString(pack('g*', ...array_fill(0, $n, 1.0)))->view(DType::Float32, [$n, 1]);
$g = fn($y, int $n) => new Graph(['y' => $y, 'z' => new Gelu(new MatMul($y, new Input('w', DType::Float32, [$n, 1])))]);
$in['w'] = $w(64); $bin['w'] = $w(840);
$cases = [
    'floor_divide by 3' => [$g(new FloorDivide($x, 3.0), 64), $in],
    'floor_divide by -0.5' => [$g(new FloorDivide($x * 1.5, -0.5), 64), $in],
    'remainder by 3' => [$g(new Remainder($x, 3.0), 64), $in],
    'fmod by 3' => [$g(new Fmod($x, 3.0), 64), $in],
    'Floor' => [$g(new Floor($x * 0.37), 64), $in],
    'byte bits' => [$g(new Reshape(new Floor($v * $unit(0)) - 2.0 * new Floor($v * $unit(1)), [64, 840]), 840), $bin],
];
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
$ref = new Skein\Project(backend: 'reference');
foreach ($cases as $name => [$g, $data]) {
    $want = $host($ref->compute($g, $data)[0]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $host($p->compute($g, $data)[0]);
    $plan = $p->plan($g); $gen = 0; $nodes = 0;
    array_walk_recursive($plan, function ($v, $k) use (&$gen, &$nodes) { if ($k === 'gen_kernels') $gen += $v; if ($k === 'computing_nodes') $nodes += $v; });
    $w = unpack('g*', $want); $o = unpack('g*', $got); $bad = 0;
    foreach ($w as $i => $a) if (!(is_nan($a) ? is_nan($o[$i]) : $a === $o[$i])) $bad++;
    echo "$name: ", $bad ? "$bad values differ from the reference" : "the reference's values", ", ", $gen >= 1 && $nodes <= 12 ? 'a generated kernel' : "$gen generated kernels, $nodes computing nodes", "\n";
}
?>
--EXPECT--
floor_divide by 3: the reference's values, a generated kernel
floor_divide by -0.5: the reference's values, a generated kernel
remainder by 3: the reference's values, a generated kernel
fmod by 3: the reference's values, a generated kernel
Floor: the reference's values, a generated kernel
byte bits: the reference's values, a generated kernel
