--TEST--
ggml: a Project made before any other Skein call names a plugin's device (round 49: the plugins were loaded with the first context, so new Project(['ggml:...' => ...]) as a script's first line said "No device")
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$p = new Skein\Project(["ggml:ggml-cpu:0" => ['budget' => '1G']]);
$d = $p->memory()['devices'][0] ?? null;
var_dump($d !== null && $d['budget'] === 1 << 30);
?>
--EXPECT--
bool(true)
