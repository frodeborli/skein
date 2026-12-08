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
$want = $flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = $flat($p->compute($g, $in)[0]);
$err = 0; foreach ($want as $k => $w) $err = max($err, abs($got[$k] - $w));
printf("erf: own kernel within 2e-7: %s, one node: %s\n", var_export($err <= 2e-7, true), var_export($nodes($p, $g) === [1, 1], true));
// AdamW: one update, then three of one step (the off-switches are read once a process: SKEIN_GGML_NO_ADAMW_SHARE=1 by hand)
$N = 64;
$I = fn(string $n, array $s) => new Input($n, DType::Float32, $s);
$run = function (array $ks) use ($I, $N, $f, $flat, $nodes) {
    $t = $I('t', []);
    $outs = [];
    foreach ($ks as $k) {
        [$w2, $m2, $v2] = array_values((new Adamw($I("w$k", [$N]), $I("g$k", [$N]), $I("m$k", [$N]), $I("v$k", [$N]), $t))->results);
        $outs += ["w$k" => $w2, "m$k" => $m2, "v$k" => $v2];
    }
    $g = new Graph($outs);
    $in = ['t' => Buffer::fromString(pack('g', 3))->view(DType::Float32, [])];
    foreach ($ks as $j => $k) $in += ["w$k" => $f([$N], 1 + $j), "g$k" => $f([$N], 0.1), "m$k" => $f([$N], 0.01), "v$k" => $f([$N], 0.001)];
    $want = array_map($flat, (new Project(backend: 'reference'))->compute($g, $in));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = array_map($flat, $p->compute($g, $in));
    $err = 0; foreach ($want as $o => $w) foreach ($w as $k => $x) $err = max($err, abs($got[$o][$k] - $x) / max(1.0, abs($x)));
    return [$err, $nodes($p, $g)[0]];
};
[$e1, $n1] = $run(['a']);
[$e3, $n3] = $run(['a', 'b', 'c']);
printf("adamw: within 1e-6 of the reference: %s; two more updates cost at least 24 nodes less than two more vectors: %s\n", var_export(max($e1, $e3) <= 1e-6, true), var_export($n3 + 24 <= 3 * $n1, true));
?>
--EXPECT--
erf: own kernel within 2e-7: true, one node: true
adamw: within 1e-6 of the reference: true; two more updates cost at least 24 nodes less than two more vectors: true
