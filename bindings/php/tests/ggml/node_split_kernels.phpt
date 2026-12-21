--TEST--
ggml: a stage on a skein-node runs its fusion groups as generated kernels, compiled on the node for the node's device (compiler round 3): a program split over the CPU here and the node's ggml-cuda, in both orders, has generated kernels in the node's stage and the results of one device. The program a node is asked about carries the device it is for (protocol 2): without it the node's backend claimed no generated kernel (a kernel is claimed for a device) and the stage ran its operations
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif();
$c = false; foreach (Skein\backends()['ggml'] ?? [] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda (the node\'s device)'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
require __DIR__ . '/fusion_split_stages.inc';
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret);
node_client($addr, $secret);
$nd = ''; foreach (Skein\backends()['node'] ?? [] as $d) if (!$nd && str_contains($d, '/ggml-cuda')) $nd = "node:$d";
$cpu = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cpu && str_starts_with($d, 'ggml-cpu')) $cpu = "ggml:$d";
$gen = [$nd => true, $cpu => false];
echo "cpu here | the node's cuda: ", split_stages($cpu, $nd, $gen), "\n";
echo "the node's cuda | cpu here: ", split_stages($nd, $cpu, $gen), "\n";
?>
--EXPECT--
cpu here | the node's cuda: two stages, each with its own kernels; as on one device
the node's cuda | cpu here: two stages, each with its own kernels; as on one device
