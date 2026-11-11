--TEST--
ggml: gradients (Skein\grad(): the backward graphs of the primitives and of the named operations, which ggml runs as primitives: where, less, equal, max, scatter_add, update_slice with static and dynamic starts, take along any axis, pad, full, pow, erf) on every ggml device equal the reference backend's: within 1e-5 of the largest on ggml-cpu, within 5e-3 on the GPUs, whose Float32 products are not Float32 (ggml-cuda's in TF32, ggml-vulkan's operands staged as Float16)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/../grad.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) $targets[$d] = ['ggml', ['device' => $d]];
$bad = gfd_backend_check($targets, fn($d) => str_starts_with($d, 'ggml-cpu') ? 1e-5 : 5e-3);   /* (ggml-cpu: Float32 products; the GPUs' are 'high', the default matmul precision: TF32-class, 5e-3 of the largest) */
echo $bad ? "$bad out of tolerance\n" : "every gradient within tolerance\n";
?>
--EXPECT--
every gradient within tolerance
