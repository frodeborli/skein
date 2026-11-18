--TEST--
pjrt: every named operation (XLA compiles the decompositions) equals the reference backend within the operation's contract, products at matmul precision 'highest'
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
$targets = [];
foreach (Skein\backends()['pjrt'] as $d) $targets[$d] = ['pjrt', ['device' => $d, 'matmul_precision' => 'highest']];
named_ops_check($targets);
?>
--EXPECT--
every case within the contract
