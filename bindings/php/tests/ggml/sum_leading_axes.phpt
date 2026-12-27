--TEST--
ggml-cuda (compiler 4): a sum over a value's leading axes (a bias's gradient: over the batch and the tokens) is summed where the value lies, with no transposing copy of it first; the sums are the reference backend's. Before, the reduced axes were made innermost by a copy of the whole value: 51 copies of 1,888 MB in a training step of a 12-layer encoder at 8,192 tokens, 12.4 ms of its 108
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Sum, Mul};

$cases = [[[4, 37, 300], [0, 1]], [[8192, 512], [0]], [[3, 5, 7, 33], [0, 1, 2]], [[2, 9, 1], [0]]];
foreach ($cases as [$shape, $axes]) {
    $n = array_product($shape);
    $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.37) * 0.5 + cos($i * 0.011);
    $x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
    $g = new Graph(['y' => new Sum(new Mul(new Input('x', DType::Float32, $shape), 2.0), $axes)]);   // (a computed value: its copy would be counted)
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, ['x' => $x])[0]->to(CpuDevice::get())->toArray();
    $want = (new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]->toArray();
    $d = 0.0; $m = 0.0;
    array_walk_recursive($want, function ($w) use (&$m) { $m = max($m, abs($w)); });
    $gf = []; array_walk_recursive($got, function ($a) use (&$gf) { $gf[] = $a; });
    $wf = []; array_walk_recursive($want, function ($a) use (&$wf) { $wf[] = $a; });
    foreach ($wf as $i => $w) $d = max($d, abs($w - $gf[$i]));
    $copies = $p->stats($g)['plans'][0]['backend_info']['view_copies'] ?? -1;
    printf("%s over %s: %s, copies of views %d\n", json_encode($shape), json_encode($axes), $d <= 1e-5 * max(1.0, $m) ? 'the reference\'s sums' : "DIFFERENT ($d)", $copies);
}
?>
--EXPECT--
[4,37,300] over [0,1]: the reference's sums, copies of views 0
[8192,512] over [0]: the reference's sums, copies of views 0
[3,5,7,33] over [0,1,2]: the reference's sums, copies of views 0
[2,9,1] over [0]: the reference's sums, copies of views 0
