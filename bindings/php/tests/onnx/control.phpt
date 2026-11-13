--TEST--
onnxruntime backend: while_loop_op() as Loop, cond_op() as If (nested either way; the libskein ONNX writer), custom_vjp_op(), and their gradients (a gradient's loop keeps its states: the Loop carries its stacks): the reference backend's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
require __DIR__ . '/../grad.inc';
require __DIR__ . '/../control.inc';
ctl_check('onnxruntime', 1e-5);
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
