--TEST--
every named operation on onnxruntime (CPU, and CUDA where there is one; its kernels where it claims the operation, the decomposition elsewhere) equals the reference backend within the operation's contract
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
require __DIR__ . '/../named_ops.inc';
$targets = ['onnxruntime cpu' => ['onnxruntime', ['providers' => ['cpu']]]];
if (in_array('cuda:0', Skein\backends()['onnxruntime'] ?? [], true)) $targets['onnxruntime cuda'] = ['onnxruntime', ['providers' => ['cuda', 'cpu']]];
named_ops_check($targets);
?>
--EXPECT--
every case within the contract
