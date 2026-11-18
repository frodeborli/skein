--TEST--
Round 58: the operation classes in the tree (ops.stub.php, ops_gen.h, ops_arginfo.h) are what tools/gen-ops.php makes of this build's operation table
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); if (!is_file(__DIR__ . '/../../../tools/gen-ops.php')) die('skip not in the source tree'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$argv = ['gen-ops.php', '--check'];
include __DIR__ . '/../../../tools/gen-ops.php';
?>
--EXPECTF--
%d operation classes, current
