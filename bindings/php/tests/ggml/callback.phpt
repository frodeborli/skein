--TEST--
ggml: a Callback between compiled parts (round 58) on every ggml device: a fixed stage, PHP on the numbers, a fixed Clamp stage; a data source; a callback returning a recipe; the reference backend's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../callback.inc';
$off = '';
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    ob_start();
    cb_check('ggml', ['device' => $d]);
    $o = ob_get_clean();
    if ($o !== "callback on ggml: as the reference backend\nthe callback ran 2 times\n") $off .= "$d: $o";
}
echo $off === '' ? "every ggml device: as the reference backend\n" : $off;
?>
--EXPECT--
every ggml device: as the reference backend
