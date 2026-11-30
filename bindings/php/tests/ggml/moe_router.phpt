--TEST--
ggml: a mixture's router (softmax, the k largest, their values over their sum) gives the reference backend's experts and weights for one token (on ggml-cuda one kernel, ggml's TOPK_MOE: round 98) and for several
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Softmax, Sum, Topk, Tanh};
$bad = [];
foreach ([[1, 1, 256, 8], [1, 1, 64, 4], [1, 5, 128, 8], [3, 2, 256, 8]] as [$B, $T, $E, $k]) {
    $x = new Input('x', DType::Float32, [$B, $T, $E]);
    [$w, $idx] = (fn($t) => [$t, $t->indices])(new Topk(new Softmax(new Tanh($x) * 4.0, -1), $k, -1));
    $g = new Graph(['w' => $w / new Sum($w, -1, true), 'ids' => $idx]);
    $v = []; for ($i = 0; $i < $B * $T * $E; $i++) $v[] = sin($i * 0.917 + 0.3) * 1.5 + cos($i * 0.131);   // (distinct values: no ties)
    $in = ['x' => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$B, $T, $E])];
    $flat = fn(array $r) => [array_values(unpack('g*', $r[0]->to(CpuDevice::get())->buffer->toString())), array_values(unpack('q*', $r[1]->to(CpuDevice::get())->buffer->toString()))];
    [$ww, $wi] = $flat((new Project(backend: 'reference'))->compute($g, $in));
    foreach (Skein\backends()['ggml'] as $d) {
        [$gw, $gi] = $flat((new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in));
        if ($gi !== $wi) $bad[] = "$d [$B, $T, $E] k=$k: other experts";
        $e = 0; foreach ($ww as $i => $val) $e = max($e, abs($val - $gw[$i]));
        if ($e > 1e-5) $bad[] = "$d [$B, $T, $E] k=$k: the weights differ by $e";
    }
}
echo $bad ? implode("\n", $bad) : 'as the reference', "\n";
?>
--EXPECT--
as the reference
