--TEST--
slot pools on onnxruntime: set_rows and attention_kv with slots equal the reference backend (the caches exactly, the output within attention's contract)
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip backend not available'); ?>
--FILE--
<?php
require __DIR__ . '/../slots.inc';
$t = [];
$t['onnxruntime'] = ['onnxruntime', []];
ob_start();
slots_check($t);
$out = ob_get_clean();
echo $out;
echo preg_match('/WRONG|DIFFERENT|OFF/', $out) ? 'FAILURES' : 'all equal', "\n";
?>
--EXPECTF--
%Aall equal
