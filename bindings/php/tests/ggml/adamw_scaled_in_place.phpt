--TEST--
ggml-cuda (compiler 4): an AdamW step of a scaled gradient (g s, s 0-d: the clip's coefficient), which the plugin's own kernel computes (VIS_ADAMW), updates the weights in place as ggml's step does: its copy of the weights is the input's memory for the run, so graph memory in place is at least three weights less than with the copies (weights, moments). As a result of its own, the new weights were held in the graph's memory and copied into the parameters after every run (the clipped chess step: 153 copies, 162 MB). The values equal the copies' run. (SKEIN_FUSE=0: the product g s is the plugin's to fold, as adamw_clip_scaled's)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_FUSE=0
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Adamw, Graph, Input, Project, MatMul, Sum};
use function Skein\grad;
$N = 1024;
$mb = $N * $N * 4;
$d = new Skein\ggml\Device('ggml-cuda:0');
$z = fn(array $shape, float $v) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $v * sin($i), range(1, max(1, array_product($shape))))))->view(DType::Float32, $shape)->to($d);
$step = function () use ($N) {
    $x = new Input('x', DType::Float32, [64, $N]);
    $w = new Input('w', DType::Float32, [$N, $N]);
    $s = new Input('s', DType::Float32, []);
    $loss = new Sum(new MatMul($x, $w));
    $gr = grad($loss, ['w' => $w]);
    [$w2, $m2, $v2] = array_values((new Adamw($w, $gr['w'] * $s, new Input('m', DType::Float32, [$N, $N]), new Input('v', DType::Float32, [$N, $N]), new Input('t', DType::Float32, [])))->results);
    return new Graph(['loss' => $loss, 'w' => $w2, 'm' => $m2, 'v' => $v2]);
};
$res = []; $gbs = []; $scaled = [];
foreach ([true, false] as $off) {
    putenv($off ? 'SKEIN_GGML_NO_COPY_IN_PLACE=1' : 'SKEIN_GGML_NO_COPY_IN_PLACE');
    $g = $step();
    $in = ['x' => $z([64, $N], 1.0), 'w' => $z([$N, $N], 0.5), 'm' => $z([$N, $N], 0.01), 'v' => $z([$N, $N], 0.001), 't' => Buffer::fromString(pack('g', 1))->view(DType::Float32, []), 's' => Buffer::fromString(pack('g', 0.25))->view(DType::Float32, [])];
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $loss = $z([], 0);
    for ($i = 0; $i < 3; $i++) $p->computeInto($g, ['loss' => $loss, 'w' => $in['w'], 'm' => $in['m'], 'v' => $in['v']], $in);
    $res[] = array_map(fn($k) => $in[$k]->to(CpuDevice::get())->buffer->toString(), ['w', 'm', 'v']);
    $plan = $p->plan($g);
    $gbs[] = $plan['plans'][0]['info']['graph_bytes'] / $mb;
    $n = 0; array_walk_recursive($plan, function ($v, $k) use (&$n) { if ($k === 'adamw_scaled') $n += $v; }); $scaled[] = $n;
}
putenv('SKEIN_GGML_NO_COPY_IN_PLACE');
printf("the same values: %s; adamw_scaled %s; graph memory in place at least three weights less than with the copies: %s\n", var_export($res[0] === $res[1], true), json_encode($scaled), var_export($gbs[1] <= $gbs[0] - 3, true));
if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%s weights in place, %s with the copies)\n", round($gbs[1], 1), round($gbs[0], 1));
?>
--EXPECT--
the same values: true; adamw_scaled [1,1]; graph memory in place at least three weights less than with the copies: true
