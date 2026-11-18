--TEST--
pjrt: Scan as one stablehlo.while (forward, and grad()'s reverse scan): the same values as the loop unrolled, within Float64 rounding
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../scan.inc';
scan_check('pjrt', 1e-12);
?>
--EXPECT--
forward: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
reverse: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
