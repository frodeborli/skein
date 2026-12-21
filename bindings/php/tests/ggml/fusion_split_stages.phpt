--TEST--
ggml-cuda and ggml-cpu: a program split over two devices is compiled half by half (compiler round 3): the half on ggml-cuda runs its fusion groups as generated kernels (formed from that half's operations alone: the cut lies inside what one device fuses as one kernel), the half on ggml-cpu runs its operations, in both orders, with the results of one device. The option 'device' beside 'devices' changes nothing: with it the whole program's kernels were formed before the cut and claimed for that device, and the operations inside them left their pins (one stage, on the other device)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = $h = false; foreach (Skein\backends()['ggml'] as $d) { if (str_starts_with($d, 'ggml-cuda')) $c = true; if (str_starts_with($d, 'ggml-cpu')) $h = true; } if (!$c || !$h) die('skip needs ggml-cuda and ggml-cpu'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/fusion_split_stages.inc';
$cuda = $cpu = ''; foreach (Skein\backends()['ggml'] as $d) { if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = "ggml:$d"; if (!$cpu && str_starts_with($d, 'ggml-cpu')) $cpu = "ggml:$d"; }
$gen = [$cuda => true, $cpu => false];
echo "cuda | cpu: ", split_stages($cuda, $cpu, $gen), "\n";
echo "cpu | cuda: ", split_stages($cpu, $cuda, $gen), "\n";
echo "cuda | cpu, 'device' named too: ", split_stages($cuda, $cpu, $gen, ['device' => substr($cuda, 5)], true), "\n";
?>
--EXPECT--
cuda | cpu: two stages, each with its own kernels; as on one device
cpu | cuda: two stages, each with its own kernels; as on one device
cuda | cpu, 'device' named too: two stages; as on one device
