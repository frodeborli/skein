--TEST--
pjrt: gradients (Skein\grad(): the backward graphs of the primitives and of the named operations) on XLA equal the reference backend's within 1e-5 of the largest at precision 'highest', within 5e-3 at XLA's default (TF32 products)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php
require __DIR__ . '/../grad.inc';
$targets = [];
foreach (Skein\backends()['pjrt'] as $d) { $targets[$d] = ['pjrt', ['device' => $d]]; $targets["$d@default"] = ['pjrt', ['device' => $d, 'precision' => 'default']]; }
$bad = gfd_backend_check($targets, fn($d) => str_ends_with($d, '@default') ? 5e-3 : 1e-5);
echo $bad ? "$bad out of tolerance\n" : "every gradient within tolerance\n";
?>
--EXPECT--
every gradient within tolerance
