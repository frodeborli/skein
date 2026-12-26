--TEST--
ggml (compiler 4, item 1+4): attention_kv, gated_delta_rule, causal_conv1d and ssm_scan over a flat token batch (starts) on each ggml device equal the reference backend's (the cases of attention_kv_varlen.phpt and recurrent_varlen.phpt): the plugin's own forms of the slot pools do not take them for their batch forms
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../attention_kv_varlen.inc';
require __DIR__ . '/../recurrent_varlen.inc';
$t = [];
foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cpu') || str_starts_with($d, 'ggml-cuda')) { $t[preg_replace('/:\d+$/', '', $d)] = ['ggml', ['device' => $d]]; }
ksort($t);
ob_start();
varlen_check($t);
varlen_check($t, [Buffers\DType::Float32, Buffers\DType::Float16], 64, 40);   // (a head dimension the plugin lowers: its own decode attention on ggml-cuda, flash attention elsewhere; a block of 16 near the cache's end)
recurrent_varlen_check($t);
$lines = array_filter(explode("\n", ob_get_clean()));
$bad = array_filter($lines, fn($l) => preg_match('/WRONG|OFF|DIFFERENT/', $l));
$devs = count(array_filter($lines, fn($l) => preg_match('/ ggml-c(pu|uda): /', $l)));
echo $bad ? implode("\n", $bad) . "\n" : "every case right on every device\n";
echo "device lines: ", $devs === 16 * count($t) ? '16 a device' : $devs, "\n";
?>
--EXPECT--
every case right on every device
device lines: 16 a device
