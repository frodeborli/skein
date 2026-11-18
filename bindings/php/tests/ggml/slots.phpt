--TEST--
slot pools on ggml: set_rows and attention_kv with slots equal the reference backend (the caches exactly, the output within attention's contract)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip backend not available'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
$t = [];
foreach (Skein\backends()['ggml'] as $dv) $t[$dv] = ['ggml', ['device' => $dv]];
ob_start();
slots_check($t);
$out = ob_get_clean();
echo $out;
echo preg_match('/WRONG|DIFFERENT|OFF/', $out) ? 'FAILURES' : 'all equal', "\n";
?>
--EXPECTF--
%Aall equal
