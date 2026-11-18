--TEST--
pjrt: WhileLoop as stablehlo.while, Cond as stablehlo.if (nested either way), CustomVjp, and their gradients: the reference backend's values (Float32, matmul precision highest)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
require __DIR__ . '/../control.inc';
ctl_check('pjrt', 1e-5, ['matmul_precision' => 'highest']);
?>
--EXPECT--
while_loop: an RNN to a limit (an integer carry; values from outside): as the reference backend
while_loop: stopped by max_trips: as the reference backend
while_loop: Newton square roots (data-dependent count): as the reference backend
cond: true branch: as the reference backend
cond: false branch: as the reference backend
cond inside a while_loop: as the reference backend
while_loop inside cond: as the reference backend
custom_vjp: sin(u) w with its own exact gradient: as the reference backend
