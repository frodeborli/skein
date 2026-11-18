--TEST--
pjrt: gradients (Skein\grad(): the backward graphs of the primitives and of the named operations) on XLA equal the reference backend's within 1e-5 of the largest at matmul precision 'highest', within 5e-3 at 'high' (TF32 products: its contract)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
$targets = [];
foreach (Skein\backends()['pjrt'] as $d) { $targets[$d] = ['pjrt', ['device' => $d, 'matmul_precision' => 'highest']]; $targets["$d@high"] = ['pjrt', ['device' => $d, 'matmul_precision' => 'high']]; }
$bad = gfd_backend_check($targets, fn($d) => str_ends_with($d, '@high') ? 5e-3 : 1e-5);
echo $bad ? "$bad out of tolerance\n" : "every gradient within tolerance\n";
?>
--EXPECT--
every gradient within tolerance
