--TEST--
ggml (widen round 11): an AdamW step whose new weights and moments go into the tensors they came from (computeInto() with the state as its own
destination, as the Trainer runs it) computes them there: the plugin's copies of the weights and moments (ggml's optimizer step updates its
operands in place) are made nothing in the inputs' memory, and the graph's memory, laid out before the first run bound them, is made again
without them. They were held in the graph's memory as well (Qwen3-0.6B's step: 9 GB). The values agree with the copies'
(SKEIN_GGML_NO_COPY_IN_PLACE=1: the copies, as before)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Adamw, Graph, Input, Project, MatMul, Sum};
use function Skein\grad;
$N = 1024;
$mb = $N * $N * 4;
foreach (Skein\backends()['ggml'] as $dev) {
    if (!in_array($dev, ['ggml-cuda:0', 'ggml-cpu:0'], true)) continue;
    $d = new Skein\ggml\Device($dev);
    $z = fn(array $shape, float $v) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $v * sin($i), range(1, array_product($shape)))))->view(DType::Float32, $shape)->to($d);
    $step = function () use ($N) {
        $x = new Input('x', DType::Float32, [64, $N]);
        $w = new Input('w', DType::Float32, [$N, $N]);
        $loss = new Sum(new MatMul($x, $w));
        $gr = grad($loss, ['w' => $w]);
        [$w2, $m2, $v2] = array_values((new Adamw($w, $gr['w'], new Input('m', DType::Float32, [$N, $N]), new Input('v', DType::Float32, [$N, $N]), new Input('t', DType::Float32, [])))->results);
        return new Graph(['loss' => $loss, 'w' => $w2, 'm' => $m2, 'v' => $v2]);
    };
    $res = [];
    $gbs = [];
    foreach ([true, false] as $off) {   // (the copies first: the device's plans share one allocator, which grows for them and is made again smaller for the step in place)
        putenv($off ? 'SKEIN_GGML_NO_COPY_IN_PLACE=1' : 'SKEIN_GGML_NO_COPY_IN_PLACE');
        $g = $step();
        $in = ['x' => $z([64, $N], 1.0), 'w' => $z([$N, $N], 0.5), 'm' => $z([$N, $N], 0.01), 'v' => $z([$N, $N], 0.001), 't' => Buffer::fromString(pack('g', 1))->view(DType::Float32, [])];
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $loss = $z([], 0);
        for ($i = 0; $i < 3; $i++) $p->computeInto($g, ['loss' => $loss, 'w' => $in['w'], 'm' => $in['m'], 'v' => $in['v']], $in);
        $res[] = array_map(fn($k) => unpack('g*', $in[$k]->to(CpuDevice::get())->buffer->toString()), ['w', 'm', 'v']);
        $gb = $p->plan($g)['plans'][0]['info']['graph_bytes'];
        $gbs[$off ? 'copies' : 'in place'] = $gb / $mb;
    }
    $diff = 0;
    foreach ([0, 1, 2] as $k) foreach ($res[0][$k] as $i => $a) $diff = max($diff, abs($a - $res[1][$k][$i]));
    printf("%s: the same values: %s; graph memory in place at least two weights less than with the copies: %s\n", $dev, var_export($diff == 0, true), var_export($gbs['in place'] <= $gbs['copies'] - 2, true));
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%s weights in place, %s with the copies)\n", round($gbs['in place'], 1), round($gbs['copies'], 1));
}
?>
--EXPECTREGEX--
(ggml-c(uda|pu):0: the same values: true; graph memory in place at least two weights less than with the copies: true\n?)+
