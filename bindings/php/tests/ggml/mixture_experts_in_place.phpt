--TEST--
ggml: (archs round 6) the experts of a mixture (a block-quantised weight of 23 MB taken by the indices the router computed, read by a product) are no host lookup on a placement without a GPU: the stage is one, the indexed product reads the chosen experts where they are (the 30B on a skein-node's CPU gathered every layer's experts to the host, in a stage of its own, and filled the node's memory), and its values equal the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) die('skip no ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Quantized, Take, Cast, Reshape, Permute, MatMul, Topk, Sigmoid};

[$E, $O, $I, $T, $k] = [64, 1024, 512, 3, 4];
$bytes = '';
for ($b = 0; $b < $E * $O * $I / 32; $b++) {   /* Q5_0 blocks: a Float16 scale, 4 bytes of fifth bits, 16 of nibbles */
    $bytes .= pack('v', 0x2400 + ($b % 16)) . pack('V', (0x9E3779B1 * ($b + 1)) & 0xFFFFFFFF);
    for ($j = 0; $j < 16; $j++) $bytes .= chr(($b * 7 + $j * 13) & 0xFF);
}
$w = new Quantized(Buffer::fromString($bytes)->view(DType::UInt8, [strlen($bytes)]), 'q5_0', [$E, $O, $I]);
$ids = new Reshape((new Topk(new Sigmoid(new Input('logits', DType::Float32, [1, $T, $E])), $k, -1))->indices, [1, -1]);   /* (a router's: one row of T * k) */
$g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
$graph = new Graph(['y' => new MatMul(new Cast(new Cast(new Input('x', DType::Float32, [1, $T * $k, 1, $I]), 'q8_1'), DType::Float32), $g)]);
$in = ['x' => Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i) / 4, range(0, $T * $k * $I - 1))))->view(DType::Float32, [1, $T * $k, 1, $I]),
       'logits' => Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 1.7) * 2, range(0, $T * $E - 1))))->view(DType::Float32, [1, $T, $E])];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$got = $p->compute($graph, $in)[0]->toArray();
$pl = $p->placement($graph, $in);
echo 'stages: ', count($pl['stages']), '; host lookups: ', count(array_filter($pl['stages'], fn($s) => $s['host_in_place'])), "\n";
$want = (new Project(backend: 'reference'))->compute($graph, $in)[0]->toArray();
$flat = function ($t) { $o = []; array_walk_recursive($t, function ($v) use (&$o) { $o[] = $v; }); return $o; };
[$a, $b] = [$flat($got), $flat($want)];
$d = 0.0; foreach ($a as $i => $v) $d = max($d, abs($v - $b[$i]));
echo count($a), ' values: ', $d < 1e-2 ? 'equal to the reference' : "differ by $d", "\n";
?>
--EXPECT--
stages: 1; host lookups: 0
12288 values: equal to the reference
