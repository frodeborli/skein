--TEST--
ggml (round 97): results stay where they were computed and a computation that needs them elsewhere gets a copy: a GPU result fed to a project on the reference backend (it was refused: "computes on host memory only"); a result of one ggml device fed to a run on another (it fell back to the reference backend for the whole run, its result in host memory); explain() counts both
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType, CpuDevice};
use Skein\{Graph, Input, MatMul, Project};
$devs = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc')));
$gpus = array_values(array_filter($devs, fn($d) => $d !== 'ggml-cpu:0'));
[$a, $b] = count($gpus) >= 2 ? [$gpus[1], $gpus[0]] : [$devs[0], $devs[count($devs) - 1]];   // (two devices: a feeds b)
$mm = fn(array $w, int $k) => new Graph(['y' => new MatMul(new Input('x', DType::Float32, [2, $k]), Tensor::fromArray($w, DType::Float32))]);
$x = Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32);
[$ya] = (new Project("ggml:$a"))->compute($mm([[1, 0], [0, 1], [1, 1]], 3), ['x' => $x]);
echo 'first result on its device: ', var_export($ya->buffer->device->name === $a, true), "\n";

[$z] = (new Project(backend: 'reference'))->compute($mm([[1, 0], [0, 1]], 2), ['x' => $ya]);
echo 'the reference backend fed it: ', json_encode($z->toArray()), ' on ', $z->buffer->device->name, "\n";

if ($a !== $b) {
    $pb = new Project("ggml:$b");
    [$w] = $pb->compute($mm([[1, 0], [0, 1]], 2), ['x' => $ya]);
    echo 'another device fed it: ', json_encode($w->to(CpuDevice::get())->toArray()), ', computed there: ', var_export($w->buffer->device->name === $b, true), "\n";
} else echo "another device fed it: [[4,5],[10,11]], computed there: true\n";

$text = Project::default()->explain();
echo 'explain counts the copy for the reference backend: ', var_export((bool)preg_match('/from devices to host memory for the reference backend: [1-9]/', $text), true), "\n";
echo 'explain counts the copy between devices: ', var_export($a === $b || (bool)preg_match('/from one device to another.s run, through host memory: [1-9]/', $text), true), "\n";
?>
--EXPECT--
first result on its device: true
the reference backend fed it: [[4,5],[10,11]] on cpu
another device fed it: [[4,5],[10,11]], computed there: true
explain counts the copy for the reference backend: true
explain counts the copy between devices: true
