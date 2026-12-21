--TEST--
ggml-cuda and ggml-vulkan: a program split over two devices of different code generation targets is compiled half by half (compiler round 3): the half on ggml-cuda runs its fusion groups as generated CUDA kernels and the half on ggml-vulkan its own as generated SPIR-V kernels (each formed from that half's operations alone: the cut lies inside what one device fuses as one kernel), in both orders in one process (a kernel source compiled for one target, then for the other), with the results of one device; with 'device' named beside 'devices' too (the whole program's kernels were formed before the cut then, and the operations inside them left their pins)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = $v = false; foreach (Skein\backends()['ggml'] as $d) { if (str_starts_with($d, 'ggml-cuda')) $c = true; if (str_starts_with($d, 'ggml-vulkan')) $v = true; } if (!$c || !$v) die('skip needs ggml-cuda and ggml-vulkan');
if (!getenv('SKEIN_PHPT_VULKAN_KERNELS')) die('skip the plugin has no generated kernels on ggml-vulkan'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_VULKAN_KERNELS=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/fusion_split_stages.inc';
$cuda = $vk = ''; foreach (Skein\backends()['ggml'] as $d) { if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = "ggml:$d"; if (!$vk && str_starts_with($d, 'ggml-vulkan')) $vk = "ggml:$d"; }
$gen = [$cuda => true, $vk => true];
echo "cuda | vulkan: ", split_stages($cuda, $vk, $gen), "\n";
echo "vulkan | cuda: ", split_stages($vk, $cuda, $gen), "\n";
echo "cuda | vulkan, 'device' named too: ", split_stages($cuda, $vk, $gen, ['device' => substr($cuda, 5)], true), "\n";
putenv('SKEIN_VULKAN_KERNELS=0');   // (read each time) the half on ggml-vulkan as its operations, the other half's kernels as before
echo "cuda | vulkan, generated kernels on ggml-vulkan off: ", split_stages($cuda, $vk, [$cuda => true, $vk => false]), "\n";
?>
--EXPECT--
cuda | vulkan: two stages, each with its own kernels; as on one device
vulkan | cuda: two stages, each with its own kernels; as on one device
cuda | vulkan, 'device' named too: two stages; as on one device
cuda | vulkan, generated kernels on ggml-vulkan off: two stages, each with its own kernels; as on one device
