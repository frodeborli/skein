--TEST--
pjrt: a Callback between compiled parts (round 58): a fixed stage, PHP on the numbers, a fixed Clamp stage; a data source; a callback returning a recipe; the reference backend's values
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../callback.inc';
cb_check('pjrt');
?>
--EXPECT--
callback on pjrt: as the reference backend
the callback ran 2 times
