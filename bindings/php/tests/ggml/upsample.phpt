--TEST--
ggml: nearest upsampling by an integer (reshape, broadcast_to, reshape: one kernel on ggml-cuda, vision.cu) equals the reference bit for bit: scales, odd sizes, a batch, Float16, and the shapes that are not the pattern
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) echo 'skip no ggml plugin'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Add, BroadcastTo, Graph, Input, Reshape};

$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0;
$up = fn($x, $n, $c, $h, $w, $kh, $kw) => new Reshape(new BroadcastTo(new Reshape($x, [$n, $c, $h, 1, $w, 1]), [$n, $c, $h, $kh, $w, $kw]), [$n, $c, $h * $kh, $w * $kw]);
$cases = [   /* shape, scale along H, along W */
    'x2' => [[1, 3, 5, 7], 2, 2], 'x3, a batch' => [[3, 2, 4, 5], 3, 3], 'x1' => [[1, 2, 3, 3], 1, 1], 'x4 of one pixel' => [[2, 5, 1, 1], 4, 4], 'x2, 33 x 65' => [[1, 4, 33, 65], 2, 2],
    'x7' => [[1, 1, 3, 2], 7, 7], 'H by 2, W by 3 (not the pattern)' => [[1, 3, 4, 5], 2, 3], 'W alone (not the pattern)' => [[2, 3, 4, 5], 1, 2],
];
foreach (Skein\backends()['ggml'] as $d) foreach ($cases as $name => [$xs, $kh, $kw]) foreach ([DType::Float32, DType::Float16] as $dt) {
    [$N, $C, $H, $W] = $xs;
    $x = new Input('x', $dt, $xs);
    $graphs = ['' => new Graph(['y' => $up($x, $N, $C, $H, $W, $kh, $kw)])];
    /* the repeated values read by more than the last reshape: not fused, the same values */
    $b = new BroadcastTo(new Reshape($x, [$N, $C, $H, 1, $W, 1]), [$N, $C, $H, $kh, $W, $kw]);
    $graphs[', the broadcast read twice'] = new Graph(['y' => new Reshape($b, [$N, $C, $H * $kh, $W * $kw]), 'z' => new Add($b, $b)]);
    foreach ($graphs as $gn => $g) {
        $in = ['x' => vis_rand($xs, 3.0, $dt)];
        $want = $ref->compute($g, $in);
        $got = (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in);
        $n++;
        foreach ($want as $j => $wv) if (vis_flat($wv) !== vis_flat($got[$j]) || $wv->shape->toArray() !== $got[$j]->shape->toArray()) { $bad++; echo "$name {$dt->name}$gn on $d: differs\n"; break; }
    }
}
echo $bad ? "$bad of $n upsampling cases differ" . vis_seed() . "\n" : "every upsampling case equals the reference\n";
foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) {
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
    $g = new Graph(['y' => $up(new Input('x', DType::Float32, [1, 2, 3, 3]), 1, 2, 3, 3, 2, 2)]);
    $p->compute($g, ['x' => vis_rand([1, 2, 3, 3])]);
    echo "own nodes on $d: ", ($p->stats($g)['plans'][0]['backend_info']['own_nodes'] ?? '?'), "\n";
}
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) echo "no ggml-cuda device: its own nodes not checked\n";
?>
--EXPECTREGEX--
(?s)every upsampling case equals the reference
(.*own nodes on ggml-cuda:0: 1\b.*|no ggml-cuda device: its own nodes not checked\n?)
