--TEST--
ggml (round 103): a device behind ggml-rpc (SKEIN_GGML_RPC=host:port) gets its link measured like any GPU's (the copies go over the network) and the placement charges it: the link is measured, slower than the local GPU's, and a small graph over the local GPU and the remote device stays on the local GPU, with the placement's explanation saying why the remote device runs nothing
--SKIPIF--
<?php
if (!extension_loaded('skein') || !in_array('ggml-rpc:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-rpc device (SKEIN_GGML_RPC=host:port of a running rpc-server)');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs a local ggml-cuda device');
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project, MatMul, Tanh};
$x = new Input('x', DType::Float32, [4, 256]);
$m = Buffers\Buffer::fromString(pack('f*', ...array_fill(0, 256 * 256, 0.001)))->view(DType::Float32, [256, 256]);
$g = new Graph(['y' => new Tanh(new MatMul(new Tanh(new MatMul($x, $m)), $m))]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0', 'ggml:ggml-rpc:0']]);
$pl = $p->placement($g);
$rpc = $pl['speeds']['ggml:ggml-rpc:0']['link_gbps'] ?? 0; $cuda = $pl['speeds']['ggml:ggml-cuda:0']['link_gbps'] ?? 0;
echo 'the remote link measured: ', $rpc > 0 ? 'yes' : 'no', "\n";
echo 'slower than the local GPU\'s: ', $rpc > 0 && $rpc < $cuda ? 'yes' : "no ($rpc against $cuda GB/s)", "\n";
echo 'stages: ', implode(', ', array_map(fn($s) => $s['device'], $pl['stages'])), "\n";
echo 'explained: ', ($e = array_values(array_filter($pl['explain'], fn($l) => str_starts_with($l, 'ggml:ggml-rpc:0 is a candidate and runs nothing')))) ? 'yes' : implode("\n", $pl['explain']), "\n";
?>
--EXPECT--
the remote link measured: yes
slower than the local GPU's: yes
stages: ggml-cuda:0
explained: yes
