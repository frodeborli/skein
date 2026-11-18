--TEST--
slot pools: set_rows(pool, slots, rows) replaces the rows of the slots; attention_kv with slots equals the one-sequence attention_kv of each row over its slot; the batch analysis accepts a pool written per row (and refuses one read otherwise)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/slots.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\{SetRows, Sum, Take};
slots_check([]);
$pool = new Input('p', DType::Float32, [4, 3]);
$s = new Input('s', DType::Int64, ['batch']); $r = new Input('r', DType::Float32, ['batch', 3]);
echo json_encode(Skein\Project::default()->stats(new Graph(['y' => new SetRows($pool, $s, $r)]))['batching']['enabled']), "\n";
echo json_encode(Skein\Project::default()->stats(new Graph(['y' => new Sum(new SetRows($pool, $s, $r))]))['batching']['reason']), "\n";
echo json_encode(Skein\Project::default()->stats(new Graph(['y' => new Take($pool, $s, 0) * 2 + $r]))['batching']['enabled']), "\n";
?>
--EXPECTF--
set_rows Float32 reference: rows 3, 1 replaced
%A
true
"reads a slot pool that the rows write (only set_rows and attention_kv write it further)"
true
