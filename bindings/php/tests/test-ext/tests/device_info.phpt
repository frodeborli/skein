--TEST--
Plugin ABI 8 (0.1.0-beta1): a backend's devices carry struct_size, kind and free_memory; Skein\devices() shows kind and free_memory (the test backend: kind not known, 3 MiB free on test:0)
--SKIPIF--
<?php if (!extension_loaded('skein_test') || !isset(Skein\backends()['test'])) die('skip needs the skein_test backend loaded as a plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
foreach (Skein\devices() as $d) {
    if ($d['backend'] !== 'test') continue;
    echo $d['name'], ': kind ', var_export($d['kind'], true), ', free ', $d['free_memory'], "\n";
}
foreach (Skein\devices() as $d) if ($d['backend'] === 'reference') echo 'reference ', $d['name'], ': kind ', $d['kind'], "\n";
?>
--EXPECT--
cpu: kind '', free 0
test:0: kind '', free 3145728
reference cpu: kind cpu
