--TEST--
pjrt: a table the graph only looks rows up in stays in host memory, a table also read by a product or looked up at computed indices stays with the work (round 67; a hand-built graph, lookup_tables.inc)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../lookup_tables.inc';
$d = Skein\backends()['pjrt'][0];
lt_run('pjrt', [], $d);
lt_quant_run('pjrt', [], $d, false);   // (XLA has no block-quantised dtype: the front makes the quantised lookup runnable there, the table on the device is not)
?>
--EXPECT--
1 table on the host: 1000 x 64 Float32, 256000 bytes, 3 runs, 12 rows, 3072 bytes sent, for the device
explain: E1 in host memory
explain: E2 with the work (also read otherwise)
explain: E3 with the work (computed indices)
0 tables on the host with lookup_tables: "device"; explain says so
results: identical bit for bit
weights on the device: the backend does not say its plans' memory
ValueError: take(): index 1000 is out of bounds for axis 0 with size 1000
quantised: 1 table on the host: 1000 x 64 Q8_0, 68000 bytes, 12 rows read, 1536 bytes sent (Float16 rows)
quantised: the table also read by a product stays with the work
quantised: as the reference bit for bit
quantised, device: ValueError (the backend has no Q8_0)
