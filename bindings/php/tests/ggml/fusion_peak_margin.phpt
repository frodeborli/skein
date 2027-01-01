--TEST--
ggml-cuda (compiler 4): fusion's memory rule forms a group that raises the plan's peak, by fusion's measure of everything the plan holds (its values, weights and inputs), by at most its margin (kernel.h FUSE_MEMORY_MARGIN, 5%), and refuses one that raises it more. It refused any group that held a byte more at a position where the plan was at its peak: with Qwen3-0.6B's tied head, whose gradient ([151936, 1024] Float32, 622 MB) is held from the head's product to the embedding's scatter, every position of the backward pass was there, and the 56 groups of the GLU's gradient (48 to 60 MB each of a 7.3 GB peak) were refused: 0.243 s a step, 0.234 with them, and 0.35 GB less working memory (the intermediates they no longer make)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Graph, Input, MatMul, Project, Reshape, Sin, Softmax, Sum, Tanh};
/* the group: a * c summed per row, times b, three products of [1024, 1024]: it holds a and c while b is made (4 MB more than the unfused
 * nodes, where the plan is at its peak). P, made first (the sum reads it) and a result, is held at every position: the plateau */
$R = 1024; $D = 1024;
$gen = fn(array $sh, float $s) => (new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute(new Graph(['v' => new Reshape(new Sin(new Arange(1, array_product($sh) + 1, 1, DType::Float32) * 0.37) * $s, $sh)]), [])[0];
$w = ['w1' => $gen([$D, $D], 0.03), 'w2' => $gen([$D, $D], 0.031), 'w3' => $gen([$D, $D], 0.029)];
foreach (['a plan that holds 128 MB throughout' => 128, 'a plan of the group alone' => 0] as $what => $mb) {
    $pr = max(1, intdiv($mb << 20, 4 * $D));
    $x = new Input('x', DType::Float32, [$R, $D]); $W = []; foreach ($w as $k => $_) $W[$k] = new Input($k, DType::Float32, [$D, $D]);
    $P = new Tanh(new Input('big', DType::Float32, [$pr, $D]));
    $x2 = $x + new Sum($P, [0], true);
    $g = new Graph(['P' => $P, 'out' => new Sum(new MatMul($x2, $W['w1']) * new MatMul($x2, $W['w3']), [1], true) * new MatMul($x, $W['w2']),
        'sm' => new Softmax($W['w1'], -1)]);   // (a named operation: the graph is bound for the backend, where fusion is)
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $p->compute($g, ['x' => $gen([$R, $D], 1.0), 'big' => $gen([$pr, $D], 1.0)] + $w);
    foreach ($p->stats($g)['plans'] as $pl) if (isset($pl['fusion_peak_bytes'])) [$unfused, $fused] = $pl['fusion_peak_bytes'];
    $raised = $fused / $unfused - 1;
    echo "$what: ", $raised > 0 ? sprintf('the group formed, the peak %s', $raised <= 0.05 ? 'raised within the margin' : sprintf('raised by %.1f%%', 100 * $raised)) : 'the group refused, the peak not raised', "\n";
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%.1f MB unfused, %.1f fused)\n", $unfused / 1048576, $fused / 1048576);
}
?>
--EXPECT--
a plan that holds 128 MB throughout: the group formed, the peak raised within the margin
a plan of the group alone: the group refused, the peak not raised
