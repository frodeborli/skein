--TEST--
ggml: WhileLoop, Cond, CustomVjp and their gradients on every ggml device equal the reference backend's (libskein runs the graph in parts: one compiled plan per loop iteration, the predicate read after it; the chosen branch's plan)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
require __DIR__ . '/../control.inc';
$off = '';
foreach (Skein\backends()['ggml'] as $d) {
    ob_start();
    ctl_check('ggml', str_starts_with($d, 'ggml-cpu') ? 1e-5 : 5e-3, ['device' => $d]);   /* (the GPUs' Float32 products: TF32-class) */
    $o = ob_get_clean();
    if (substr_count($o, 'as the reference backend') !== 8) $off .= "$d:\n$o";
}
echo $off === '' ? "every device: every case as the reference backend\n" : $off;
?>
--EXPECT--
every device: every case as the reference backend
