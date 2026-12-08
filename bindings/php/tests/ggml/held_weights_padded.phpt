--TEST--
ggml (widen round 13): what a plan says it holds (placement()'s 'ran' backend_bytes, plan_memory()) counts each weight as its buffer takes it, its size padded to the buffer's alignment, as the estimate has since round 12. It counted the bare bytes: 16 weights of 4 values held 256 bytes by its account, the estimate 16 aligned blocks; the memory gate's RNN forward on ggml-cuda (about 1 KB of small weights) came to 0.487 of its estimate, under the gate's 0.5
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
foreach (array_filter(Skein\backends()['ggml'], fn($d) => in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)) as $d) {
    $y = new Input('x', DType::Float32, [4]);
    for ($k = 0; $k < 16; $k++) $y = $y * Buffer::fromString(pack('g*', 1 + $k, 2, 3, 4))->view(DType::Float32, [4]);   /* 16 captured weights of 16 bytes */
    $g = new Graph(['y' => $y]);
    $in = ['x' => Buffer::fromString(pack('g*', 1, 1, 1, 1))->view(DType::Float32, [4])];
    $p = new Project(backend: 'auto', options: ['devices' => ["ggml:$d"]]);
    $p->compute($g, $in);
    $pl = $p->placement($g, $in);
    $w = $pl['stages'][0]['weights'];
    echo "$d: the estimate's weights above their bare bytes: ", var_export($w > 16 * 16, true), "; held at least those: ", var_export($pl['ran'][0]['backend_bytes'] >= $w, true), "\n";
}
?>
--EXPECTREGEX--
(ggml-c(uda|pu):0: the estimate's weights above their bare bytes: true; held at least those: true\n?)+
