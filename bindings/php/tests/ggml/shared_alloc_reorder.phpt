--TEST--
ggml: a plan run after another plan of as many values of the same sizes in another order lays its graph out again (ggml_gallocr_alloc_graph() took the other's layout: after a ggml-vulkan or ggml-metal reordering, x + t after t + x gave x + x; operators.phpt's x += Tensor on Metal), on every ggml device
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Input, Project};
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    $xv = T(DType::Int8, [3], [100, -7, 9]);
    $t = T(DType::Int16, [3], [2, 3, 1]);
    $x = new Input('x', DType::Int8, [3]);
    $r = [];
    foreach ([$x + $t, $t + $x, $x + $t, $x - $t] as $e) $r[] = json_encode($p->compute($e, ['x' => $xv])->toArray());
    $f = new Input('f', DType::Float32, [3]);
    $u = T(DType::Float32, [3], [0.5, 0.25, 2]);
    foreach ([$f * $u, $u * $f, $f * $u] as $e) $r[] = json_encode($p->compute($e, ['f' => T(DType::Float32, [3], [2, 4, 8])])->toArray());
    echo $name, ': ', implode(' ', $r), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: \[102,-4,10\] \[102,-4,10\] \[102,-4,10\] \[98,-10,8\] \[1,1,16\] \[1,1,16\] \[1,1,16\]\n?)+
