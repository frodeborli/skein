--TEST--
ggml (round 97): the default project runs a graph that names no device on the best device found (a GPU, else ggml-cpu), not on the reference backend, and explain() says which and why; a project or recipe that names the reference backend runs there; a graph the device does not run all of is placed over it, ggml-cpu and the reference backend (explain() says what moved and why)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType, CpuDevice};
use Skein\{Graph, Input, MatMul, Project};
function graph(): Graph {
    return new Graph(['y' => new MatMul(new Input('x', DType::Float32, [2, 3]), Tensor::fromArray([[1, 0], [0, 1], [1, 1]], DType::Float32))]);
}
function backends_of(Project $p, Graph $g): string {
    return implode(',', array_unique(array_map(fn($x) => $x['backend'], $p->stats($g)['plans'])));
}
$x = ['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32)];
$ggml = array_map(fn($d) => "ggml:$d", array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc'))));
$gpu = array_values(array_filter($ggml, fn($t) => $t !== 'ggml:ggml-cpu:0'));
$expect = $gpu[0] ?? 'ggml:ggml-cpu:0';

// no device named: the best device found
$g = graph();
[$y] = $g->compute($x);
echo json_encode($y->to(CpuDevice::get())->toArray()), "\n";
echo 'backend: ', backends_of(Project::default(), $g), "\n";
echo 'device is the expected one: ', var_export($y->buffer->device->name === substr($expect, 5), true), "\n";
$line = array_values(array_filter(explode("\n", Project::default()->explain()), fn($l) => str_contains($l, 'names no device')))[0];
echo 'explain names it: ', var_export(str_contains($line, $expect), true), "\n";

// added to the default project with a name only: still the best device
$g2 = graph();
Project::default()->add($g2, name: 'named');
Project::default()->compute($g2, $x);
echo 'added with a name: ', backends_of(Project::default(), $g2), "\n";

// the reference backend, named: there
$g3 = graph();
Project::default()->add($g3, backend: 'reference');
[$y3] = Project::default()->compute($g3, $x);
echo 'added with backend reference: ', backends_of(Project::default(), $g3), ' ', json_encode($y3->toArray()), "\n";
$p = new Project(backend: 'reference');
$g4 = graph();
$p->compute($g4, $x);
echo 'a project with backend reference: ', backends_of($p, $g4), "\n";

// (regression) a graph the chosen device's backend does not run all of (ggml holds no Float64): placed over that device, ggml's CPU device and the
// reference backend; what the device runs stays on it, and explain() names the operation that moved and why (it ran on the reference backend whole)
$n = 2048; $r = 256;
$wf = Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 0.01, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$xf = Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i), range(0, $r * $n - 1))))->view(DType::Float32, [$r, $n]);
$h = new Input('x', DType::Float32, [$r, $n]);
for ($i = 0; $i < 4; $i++) $h = new Skein\Tanh(new MatMul($h, $wf));
$g5 = new Graph(['y' => new Skein\Contiguous(new Skein\Cast($h, DType::Float64))]);
[$y5] = $g5->compute(['x' => $xf]);
[$r5] = (new Project(backend: 'reference'))->compute($g5, ['x' => $xf]);
$d = 0.0; foreach ($y5->toArray() as $k => $row) foreach ($row as $c => $v) $d = max($d, abs($v - $r5[$k][$c]));
echo 'Float64 result: ', $y5->dtype->name, ', within matmul precision medium of the reference: ', var_export($d < 1e-2, true), "\n";
// (the cast to Float64 wherever the placement puts it: ggml-metal claims it, on ggml-cuda it goes to ggml-cpu or the reference backend)
foreach (Project::default()->placement($g5)['stages'] as $st)
    if ($c = array_diff_key($st['op_counts'], ['cast' => 1])) echo '  ', $st['target'] === $expect ? 'the chosen device' : $st['target'], ': ', json_encode($c), "\n";
$ev = array_values(array_filter(explode("\n", Project::default()->explain()), fn($l) => str_contains($l, 'names no device (outputs y)')));
echo 'explain: ', var_export(count($ev) === 1 && str_contains($ev[0], 'contiguous of dtype float64') && str_contains($ev[0], "It runs placed over $expect"), true), "\n";
?>
--EXPECT--
[[4,5],[10,11]]
backend: ggml
device is the expected one: true
explain names it: true
added with a name: ggml
added with backend reference: reference [[4,5],[10,11]]
a project with backend reference: reference
Float64 result: Float64, within matmul precision medium of the reference: true
  the chosen device: {"matmul":4,"tanh":4}
  reference:cpu: {"contiguous":1}
explain: true
