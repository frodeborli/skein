--TEST--
ggml: common subexpressions (compiler round 2) merge values only: two random draws of one seed at an Rng's two offsets (offset + 0, offset + 1 block) stay two draws and differ; two equal set_rows into two pools both write their pool; two equal set_rows into one pool, two equal scatter_adds and two equal results the graph names under two names stay that many results; all as the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Cast, Philox, SetRows, ScatterAdd};
$i64 = fn(int $v) => Buffer::fromString(pack('q', $v))->view(DType::Int64, []);
$f32 = fn(array $v, array $s) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$i32 = fn(array $v) => Buffer::fromString(pack('l*', ...$v))->view(DType::Int32, [count($v)]);
$seed = new Input('seed', DType::Int64, []); $off = new Input('offset', DType::Int64, []);
$p1 = new Input('p1', DType::Float32, [4, 3]); $p2 = new Input('p2', DType::Float32, [4, 3]);
$idx = new Input('idx', DType::Int32, [2]); $rows = new Input('rows', DType::Float32, [2, 3]);
$x = new Input('x', DType::Float32, [4, 3]);
$g = new Graph([
    'r0' => new Philox($seed, new Add($off, new Cast(0, DType::Int64)), [8]),
    'r1' => new Philox($seed, new Add($off, new Cast(1, DType::Int64)), [8]),
    'w1' => new SetRows($p1, $idx, $rows), 'w2' => new SetRows($p2, $idx, $rows), 'w1b' => new SetRows($p1, $idx, $rows),
    's1' => new ScatterAdd($x, $idx, $rows, 0), 's2' => new ScatterAdd($x, $idx, $rows, 0),
    'e' => new Add($x, 1.0), 'f' => new Add($x, 1.0),
]);
$zeros = $f32(array_fill(0, 12, 0.0), [4, 3]);
$in = ['seed' => $i64(42), 'offset' => $i64(5), 'p1' => $zeros, 'p2' => $f32(range(1, 12), [4, 3]), 'idx' => $i32([3, 1]), 'rows' => $f32([7, 8, 9, 4, 5, 6], [2, 3]), 'x' => $f32(range(0, 11), [4, 3])];
$names = ['r0', 'r1', 'w1', 'w2', 'w1b', 's1', 's2', 'e', 'f'];   /* (compute's results: in the graph's order) */
$ref = array_combine($names, array_values((new Project(backend: 'reference'))->compute($g, $in)));
$bytes = fn($t) => $t->to(CpuDevice::get())->buffer->toString();
$bad = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $out = (new Project(backend: 'auto', options: ['devices' => ["ggml:$d", 'reference:cpu']]))->compute($g, $in);   /* (Philox's UInt32 counters: placed on the reference where ggml holds no UInt32) */
    if (count($out) !== count($names)) { $bad[] = "$d: " . count($out) . ' results'; continue; }
    $out = array_combine($names, array_values($out));
    foreach ($ref as $k => $t) if (!isset($out[$k]) || $bytes($out[$k]) !== $t->buffer->toString()) $bad[] = "$d $k: not as the reference";
    if ($bytes($out['r0']) === $bytes($out['r1'])) $bad[] = "$d: the two draws are one";
    if ($bytes($out['w1']) === $bytes($out['w2'])) $bad[] = "$d: the two pools are one";
}
echo implode(' ', unpack('g*', $ref['w1']->buffer->toString())), "\n";
echo $bad ? implode("\n", $bad) : 'values merged only; as the reference', "\n";
?>
--EXPECT--
0 0 0 4 5 6 0 0 0 7 8 9
values merged only; as the reference
