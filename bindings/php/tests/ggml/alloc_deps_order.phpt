--TEST--
ggml: the views that keep a fused kernel's tensors allocated (graph_optimize's alloc deps, ggml 1.0) come after every tensor they keep: ggml-metal matches its fusions by the operations of neighbouring nodes alone, so the gradient of tanh gelu (two ADDs side by side that do not read each other) asked to keep the first's operands until the second, which ggml-metal then moved ahead of them; the view placed after it made order_for_memory()'s expansion of the graph abort the process (ggml_build_forward_expand: GGML_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor)). On every ggml device, as the reference within 1e-5 of the largest
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Gelu, Graph, Input, Mul, Project, Sum};
$x = new Input('x', DType::Float32, [7]);
$c = new Input('c', DType::Float32, [7]);
$g = new Graph(['g' => Skein\grad(new Sum(new Mul(new Gelu($x, true), $c)), ['x' => $x])['x']]);
$vals = ['x' => Tensor::fromArray([-2, -1, -0.2, 0, 0.1, 1, 3], DType::Float32), 'c' => Tensor::fromArray([1, -0.5, 2, 1, 0.25, -1, 0.5], DType::Float32)];
[$want] = (new Project(backend: 'reference'))->compute($g, $vals);
$want = $want->toArray();
$scale = max(array_map('abs', $want));
foreach (Skein\backends()['ggml'] as $d) {
    [$got] = (new Project(prefer: 'accuracy', backend: 'ggml', options: ['device' => $d]))->compute($g, $vals);
    $diff = max(array_map(fn($a, $b) => abs($a - $b), $want, $got->toArray()));
    echo $d, ': ', $diff <= 1e-5 * $scale ? 'as the reference' : sprintf('differs by %.3g of the largest', $diff / $scale), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: as the reference\n?)+
