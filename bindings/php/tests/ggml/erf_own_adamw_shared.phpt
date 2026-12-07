--TEST--
ggml (widen round 12): erf on ggml-cuda as one kernel of the plugin's (CUDA's erff; the polynomial was about ten passes and two full-size
constants: ViT-B/16's GELU gradients spent about 40 ms of a 265 ms step there), within Abramowitz and Stegun's bound of the reference; and the
AdamW updates of one step share their parameter vector (lr, betas, eps, weight decay and the bias corrections from t: 14 small kernels, made
for each of ResNet-50's 161 updates), with the same results as one vector per update (SKEIN_GGML_NO_ADAMW_SHARE=1)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Adamw, Erf, Graph, Input, Project};
$f = fn(array $s, float $a) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $a * sin($i * 0.37), range(1, array_product($s)))))->view(DType::Float32, $s);
$flat = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$nodes = function (Project $p, Graph $g) { $i = $p->plan($g)['plans'][0]['info']; return [$i['nodes'], $i['own_nodes']]; };
// erf
$g = new Graph(['y' => new Erf(new Input('x', DType::Float32, [256, 1024]))]);
$in = ['x' => $f([256, 1024], 3.0)];
$want = $flat((new Project(backend: 'reference'))->compute($g, $in)['y']);
$pr = [];
foreach ([false, true] as $off) {
    putenv($off ? 'SKEIN_GGML_NO_OWN_ERF=1' : 'SKEIN_GGML_NO_OWN_ERF');
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $flat($p->compute($g, $in)['y']);
    $err = 0; foreach ($want as $k => $w) $err = max($err, abs($got[$k] - $w));
    $pr[$off ? 'polynomial' : 'own'] = [$err, $nodes($p, $g)];
}
putenv('SKEIN_GGML_NO_OWN_ERF');
printf("erf: own kernel within 2e-7: %s, one node: %s; the polynomial within 2e-7: %s, more nodes: %s\n", var_export($pr['own'][0] <= 2e-7, true), var_export($pr['own'][1] === [1, 1], true),
    var_export($pr['polynomial'][0] <= 2e-7, true), var_export($pr['polynomial'][1][0] > 5, true));
// AdamW: three updates of one step
$N = 64;
$I = fn(string $n, array $s) => new Input($n, DType::Float32, $s);
$t = $I('t', []);
$outs = [];
foreach (['a', 'b', 'c'] as $k) {
    [$w2, $m2, $v2] = array_values((new Adamw($I("w$k", [$N]), $I("g$k", [$N]), $I("m$k", [$N]), $I("v$k", [$N]), $t))->results);
    $outs += ["w$k" => $w2, "m$k" => $m2, "v$k" => $v2];
}
$g = new Graph($outs);
$in = ['t' => Buffer::fromString(pack('g', 3))->view(DType::Float32, [])];
foreach (['a', 'b', 'c'] as $j => $k) $in += ["w$k" => $f([$N], 1 + $j), "g$k" => $f([$N], 0.1), "m$k" => $f([$N], 0.01), "v$k" => $f([$N], 0.001)];
$r = [];
foreach ([false, true] as $off) {
    putenv($off ? 'SKEIN_GGML_NO_ADAMW_SHARE=1' : 'SKEIN_GGML_NO_ADAMW_SHARE');
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $res = $p->compute($g, $in);
    $r[] = [array_map($flat, $res), $nodes($p, $g)[0]];
}
putenv('SKEIN_GGML_NO_ADAMW_SHARE');
printf("adamw: the same results: %s; shared, at least 24 nodes fewer: %s\n", var_export($r[0][0] === $r[1][0], true), var_export($r[0][1] + 24 <= $r[1][1], true));
?>
--EXPECT--
erf: own kernel within 2e-7: true, one node: true; the polynomial within 2e-7: true, more nodes: true
adamw: the same results: true; shared, at least 24 nodes fewer: true
