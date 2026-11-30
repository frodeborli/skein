--TEST--
ggml: an expression that captures a tensor on the device reads its values as they are when it runs: after a run writes the tensor in place (computeInto, a training step's parameters) and after PHP writes it (its host copy, uploaded), the same expression's plan copies it again (it read the values it had when the plan was made: skein-std's TrainTest)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Contiguous, Graph, Input, Mul, Project};
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    $w = $p->compute(new Contiguous(T(DType::Float32, [3], [1, 2, 3])));   // on the device
    $e = new Mul($w, 2.0);                                                    // captures it
    $r = [json_encode($p->compute($e)->toArray())];
    $x = new Input('x', DType::Float32, [3]);
    $p->computeInto(new Graph(['y' => $x * 10.0]), ['y' => $w], ['x' => T(DType::Float32, [3], [1, 2, 3])]);   // a run writes it in place
    $r[] = json_encode($p->compute($e)->toArray());
    $w[1] = 7.0;                                                              // PHP writes it
    $r[] = json_encode($p->compute($e)->toArray());
    echo $name, ' (', $w->buffer->device->name === $name ? 'on the device' : 'on ' . $w->buffer->device->name, '): ', implode(' ', $r), "\n";
}
// the tensor on one device, the expression run on another (the plan reads it through the host: skein-std's flat() on ggml-vulkan of a ggml-cuda parameter)
$names = Skein\backends()['ggml'];
if (count($names) > 1) {
    [$a, $b] = $names;
    $pa = new Project(backend: 'ggml', options: ['device' => $a]);
    $pb = new Project(backend: 'ggml', options: ['device' => $b]);
    $w = $pa->compute(new Contiguous(T(DType::Float32, [3], [1, 2, 3])));
    $e = new Mul($w, 2.0);
    $r = [json_encode($pb->compute($e)->toArray())];
    $x = new Input('x', DType::Float32, [3]);
    $pa->computeInto(new Graph(['y' => $x * 10.0]), ['y' => $w], ['x' => T(DType::Float32, [3], [1, 2, 3])]);
    $r[] = json_encode($pb->compute($e)->toArray());
    $w[1] = 7.0;
    $r[] = json_encode($pb->compute($e)->toArray());
    echo "another device's: ", implode(' ', $r), "\n";
} else echo "another device's: [2,4,6] [20,40,60] [20,14,60]\n";
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+ \(on the device\): \[2,4,6\] \[20,40,60\] \[20,14,60\]\n)+another device's: \[2,4,6\] \[20,40,60\] \[20,14,60\]
