--TEST--
iree: every named operation (IREE compiles the decompositions) equals the reference backend within the operation's contract, on the CPU and every GPU target
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
require __DIR__ . '/../named_ops.inc';
$targets = ['iree-cpu' => ['iree', []]];
foreach (Skein\iree\devices() as $d) if ($d['kind'] !== 'cpu' && !str_contains($d['label'], 'llvmpipe') && !getenv('SKEIN_IREE_NO_GPU')) $targets[$d['name']] ??= ['iree', ['target' => $d['name']]];
// known: IREE's CUDA code gives non-finite values for attention_kv in Float16, one token, either cache layout (plugins/iree/NOTES.md)
named_ops_check($targets, ['attention_kv Float16 T=1@iree-cuda:0', 'attention_kv Float16 T=1 window=3@iree-cuda:0', 'attention_kv Float16 T=1 positions@iree-cuda:0']);
?>
--EXPECTF--
every case within the contract%A
