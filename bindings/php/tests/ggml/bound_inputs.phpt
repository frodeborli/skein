--TEST--
ggml: a plan run with a ggml tensor as its input and then with a host tensor reads the host tensor (regression, round 24: views of the input kept the memory bound the run before); Float64 scalar inputs (AdamW's hyperparameters) as Float32
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Adamw, Cast, Permute};
$a = Buffer::fromString(pack('g*', ...range(1, 12)))->view(DType::Float32, [3, 4]);
$b = Buffer::fromString(pack('g*', ...range(101, 112)))->view(DType::Float32, [3, 4]);
$x = new Input('x', DType::Float32, [3, 4]);
foreach (Skein\backends()['ggml'] as $dev) {
    $made = (new Project(backend: 'ggml', options: ['device' => $dev]))->compute((new Graph(['y' => $x * 1.0])), ['x' => $a])[0];   /* a ggml tensor */
    $g = new Graph(['t' => new Permute($x, [1, 0])]);
    $pd = new Project(backend: 'ggml', options: ['device' => $dev]);
    $first = $pd->compute($g, ['x' => $made])[0]->to(Buffers\CpuDevice::get())->toArray();
    $second = $pd->compute($g, ['x' => $b])[0]->to(Buffers\CpuDevice::get())->toArray();
    echo "$dev: ", json_encode($first[0]), ' then ', json_encode($second[0]), "\n";
}
$p = new Input('p', DType::Float32, [2]); $gr = new Input('g', DType::Float32, [2]);
$h = []; foreach (['lr', 'b1', 'b2', 'eps', 'wd'] as $k) $h[$k] = new Input($k, DType::Float64, []);
[$p2] = array_values((new Adamw($p, $gr, $p * 0.0, $p * 0.0, new Cast(new Input('t', DType::Int64, []), DType::Float32), $h['lr'], $h['b1'], $h['b2'], $h['eps'], $h['wd']))->results);
$f64 = fn(float $v) => Buffer::fromString(pack('e', $v))->view(DType::Float64, []);
$in = ['p' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [2]), 'g' => Buffer::fromString(pack('g*', 0.5, -1))->view(DType::Float32, [2]),
    't' => Buffer::fromString(pack('q', 1))->view(DType::Int64, []), 'lr' => $f64(0.1), 'b1' => $f64(0.9), 'b2' => $f64(0.999), 'eps' => $f64(1e-8), 'wd' => $f64(0.0)];
$want = (new Project(backend: 'reference'))->compute((new Graph(['p' => $p2])), $in)[0]->toArray();
$got = (new Project(backend: 'ggml'))->compute((new Graph(['p' => $p2])), $in)[0]->to(Buffers\CpuDevice::get())->toArray();
echo 'adamw with Float64 hyperparameters (held as Float32: within 1e-5): ', abs($want[0] - $got[0]) < 1e-5 && abs($want[1] - $got[1]) < 1e-5 ? 'as the reference' : json_encode([$want, $got]), "\n";
?>
--EXPECTF--
%s: [1,5,9] then [101,105,109]
%a
adamw with Float64 hyperparameters (held as Float32: within 1e-5): as the reference
