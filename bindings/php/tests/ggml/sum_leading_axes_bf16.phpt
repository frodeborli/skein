--TEST--
ggml-cuda (compiler 4): a sum over the leading axes of a BFloat16 value (autocast's gradient of a bias) reads the BFloat16 values as they are and sums them in Float32, as torch's: no Float32 copy of the value first (the chess encoder's step: 103 column sums, 12 of them of [2048, 128, 64] GELU gradients converted first), within the reference's sums of the same BFloat16 values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Cast, Graph, Input, Project, Sum, Mul};
foreach ([[[32, 64, 1024], [0, 1]], [[4096, 512], [0]], [[3, 7, 33], [0, 1]], [[9, 6, 1], [0]]] as [$shape, $axes]) {
    $n = array_product($shape);
    $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.37) * 0.5 + cos($i * 0.011);
    $x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
    $nodes = [];
    foreach ([DType::BFloat16, DType::Float32] as $dt) {
        $h = new Mul(new Input('x', DType::Float32, $shape), 2.0);
        $g = new Graph(['y' => new Cast(new Sum($dt === DType::Float32 ? $h : new Cast($h, $dt), $axes), DType::Float32)]);
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
        $got = $p->compute($g, ['x' => $x])[0]->to(CpuDevice::get())->toArray();
        $nodes[$dt->name] = $p->stats($g)['plans'][0]['backend_info']['computing_nodes'];
        if ($dt !== DType::BFloat16) continue;
        $want = (new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]->toArray();
        $gf = []; array_walk_recursive($got, function ($a) use (&$gf) { $gf[] = $a; });
        $wf = []; array_walk_recursive($want, function ($a) use (&$wf) { $wf[] = $a; });
        $d = 0.0; $m = 0.0;
        foreach ($wf as $i => $w) { $d = max($d, abs($w - $gf[$i])); $m = max($m, abs($w)); }
        $ok = $d <= 2 ** -8 * max(1.0, $m);   // (the sums rounded to BFloat16: one rounding apart at most)
    }
    /* (the BFloat16 value's: the Float32 value's nodes and its three casts, to BFloat16, the sum's to BFloat16 and back; no fourth, a copy of the value) */
    printf("%s over %s: %s, %s\n", json_encode($shape), json_encode($axes), $ok ? "the reference's sums" : "DIFFERENT ($d)",
        $nodes['BFloat16'] <= $nodes['Float32'] + 3 ? 'no copy of the value' : "$nodes[BFloat16] computing nodes, the Float32 value's $nodes[Float32]");
}
?>
--EXPECT--
[32,64,1024] over [0,1]: the reference's sums, no copy of the value
[4096,512] over [0]: the reference's sums, no copy of the value
[3,7,33] over [0,1]: the reference's sums, no copy of the value
[9,6,1] over [0]: the reference's sums, no copy of the value
