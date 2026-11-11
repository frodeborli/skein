--TEST--
ggml: every named operation that a ggml device runs (its kernels where it claims the operation, the decomposition otherwise) equals the reference backend within the operation's contract; the ones it cannot run (neither claimed nor decomposable in 4 dimensions) are listed as known
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/../named_ops.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) $targets[$d] = ['ggml', ['device' => $d]];
/* not claimed, and their decompositions need values of 5 dimensions (ggml has 4): attention with a mask (ggml's mask is additive Float16),
 * gated_delta_rule with dk != dv (ggml_gated_delta_net has square states) */
$known = [];
foreach ($targets as $label => $_) foreach (['Float32', 'Float16'] as $n) array_push($known, "attention $n@$label", "gated_delta_rule $n T=1 dv=8@$label", "gated_delta_rule $n T=5 dv=8@$label");
/* ggml-cuda's flash attention has no kernel for heads of 16 features (the models' 64 .. 256 it has) */
foreach ($targets as $label => $_) if (str_starts_with($label, 'ggml-cuda')) foreach (['Float32', 'Float16'] as $n) foreach (['T=1', 'T=3', 'T=1 window=3', 'T=3 window=3', 'T=3 window=1', 'T=1 positions', 'T=3 positions'] as $c) $known[] = "attention_kv $n $c@$label";
named_ops_check($targets, $known);
?>
--EXPECTF--
every case within the contract
(%d known defects not run)
