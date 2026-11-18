--TEST--
ggml: gradients (Skein\grad(): the backward graphs of the primitives and of the named operations, which ggml runs as primitives: where, less, equal, max, scatter_add, update_slice with static and dynamic starts, take along any axis, pad, full, pow, erf) on every ggml device equal the reference backend's: within 1e-5 of the largest on ggml-cpu, within 1e-2 on the GPUs at matmul precision 'high' (ggml-cuda's and ggml-vulkan's batched Float32 products are TF32-class; ggml-metal declines its batched Float32 products: Float16-staged)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) $targets[$d] = ['ggml', ['device' => $d]];
$bad = gfd_backend_check($targets, fn($d) => str_starts_with($d, 'ggml-cpu') ? 1e-5 : 1e-2);   /* (ggml-cpu: Float32 products; the GPUs' are 'high', the default matmul precision: TF32-class; 1e-2 of the largest, as README-PHP.md says: ggml-vulkan's AdamW gradients are 5.8e-3 off in one order of the graph's nodes) */
echo $bad ? "$bad out of tolerance\n" : "every gradient within tolerance\n";
?>
--EXPECT--
every gradient within tolerance
