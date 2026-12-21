--TEST--
ggml: fusion rewrites the graph once (compiler round 2, SKEIN_FUSE=1): a kernel that reads a product of an earlier kernel's value reads the rewritten product, not the product of the graph before fusion (it did: the plan then computed the layer twice, each product's weight read by two products, and the products of one activation were no longer joined). Two layers of add, RMS norm and q, k products, each product's softmax fused: the products of each layer's activation joined (4: the bug left none), the values as the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Tanh, RmsNorm, MatMul, Permute, Softmax};
$H = 256;
$f32 = fn(array $s, float $seed) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37 + $seed) * 0.05, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$lin = fn($x, $w) => new MatMul($x, new Permute($w, [1, 0]));
$x = new Input('x', DType::Float32, [1, 'seq', $H]);
$h = $x; $outs = [];
for ($l = 0; $l < 2; $l++) {
    $n = new RmsNorm(new Add(new Tanh($h), $h), $f32([$H], 1.0 + $l), 1e-6);
    $q = $lin($n, $f32([$H, $H], 2.0 + $l)); $k = $lin($n, $f32([$H, $H], 3.0 + $l));
    $outs["q$l"] = new Softmax(new Tanh($q) * 2.0, -1); $outs["k$l"] = new Softmax(new Tanh($k) + 1.0, -1);
    $h = new Add($q, $k);
}
$outs['h'] = $h;
$g = new Graph($outs);
$in = ['x' => $f32([1, 3, $H], 7.0)];
$ref = (new Project(backend: 'reference'))->compute($g, $in);
$bad = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (!str_starts_with($d, 'ggml-cuda')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $out = $p->compute($g, $in);
    $info = $p->stats($g)['plans'][0]['backend_info'];
    foreach ($ref as $key => $t) {
        $a = unpack('g*', $out[$key]->to(CpuDevice::get())->buffer->toString()); $r = unpack('g*', $t->buffer->toString()); $m = 0.0;
        foreach ($a as $i => $v) $m = max($m, abs($v - $r[$i]) / max(1.0, abs($r[$i])));
        if ($m > 2e-5) $bad[] = "$d $key: $m from the reference";
    }
    if (($info['gen_kernels'] ?? 0) < 1) $bad[] = "$d: no generated kernel";
    if ($info['joined_products'] !== 4) $bad[] = "$d: {$info['joined_products']} products joined, not 4";
}
echo $bad ? implode("\n", $bad) : 'one graph; products joined; as the reference', "\n";
?>
--EXPECT--
one graph; products joined; as the reference
