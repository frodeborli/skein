--TEST--
ggml: group_norm (and silu(group_norm(x)), one kernel on ggml-cuda: vision.cu) and layer_norm on every ggml device equal the reference: group shapes, no weight or bias, a large mean, groups longer than a block of the sums, Float16
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets[$d] = ['ggml', ['device' => $d]];
vis_gn_check($targets);
foreach ($targets as $d => $t) if (str_starts_with($d, 'ggml-cuda')) vis_gn_check(["$d group_norm_kernel=off" => ['ggml', ['device' => $d, 'group_norm_kernel' => 'off']]]);
vis_ln_check($targets);
foreach ($targets as $d => $t) if (str_starts_with($d, 'ggml-cuda')) vis_ln_check(["$d group_norm_kernel=off" => ['ggml', ['device' => $d, 'group_norm_kernel' => 'off']]]);
?>
--EXPECTF--
every group_norm case within the contract%Aevery layer_norm case within the contract%A
