--TEST--
ggml: every named operation that a ggml device runs (its kernels where it claims the operation, the decomposition otherwise) equals the reference backend within the operation's contract; the ones out of it are listed as known
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) $targets[$d] = ['ggml', ['device' => $d]];
/* gated_delta_rule with dk != dv (ggml_gated_delta_net has square states) runs as its decomposition, whose chunked form is products: ggml-vulkan's
 * Float32 products round their operands to Float16 (its shaders stage them as half), 1.5e-4 off for T = 5, over the operation's 1e-4 */
$known = [];
foreach ($targets as $label => $_) if (str_starts_with($label, 'ggml-vulkan')) foreach (['Float32', 'Float16'] as $n) $known[] = "gated_delta_rule $n T=5 dv=8@$label";
named_ops_check($targets, $known);
?>
--EXPECTF--
every case within the contract%A
