--TEST--
Skein\Project in a reference cycle: the cycle collector frees it without touching freed memory (get_gc returned the object's own settings table, which the collector marks as an array of its own: a resumed Trainer's optimizer settings corrupted the heap)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Skein\Project;
final class Holder { public $project; public $self; public $fn; }
for ($i = 0; $i < 2000; $i++) {
    $h = new Holder();
    $h->self = $h;   // a cycle the Project is part of
    $h->project = new Project(prefer: 'balance', matmulPrecision: 'highest', deterministic: true, fusedKernels: true);
    $w = new Holder();   // a cycle through the Project: its options are arrays, the holder holds the project and a closure of itself
    $w->project = new Project(backend: 'reference', options: ['a' => [1, 2]]);
    $w->fn = function () use ($w) { return $w; };
    unset($h, $w);
    if ($i % 100 === 99) gc_collect_cycles();
}
$n = gc_collect_cycles();
$s = gc_status();
echo $s['collected'] >= 4000 ? "collected the cycles\n" : "collected {$s['collected']}\n";
$c = new Project(prefer: 'accuracy', matmulPrecision: 'medium');
echo json_encode(array_map(fn($v) => $v['value'], array_intersect_key($c->settings(), ['prefer' => 1, 'matmul_precision' => 1]))), "\n";
?>
--EXPECT--
collected the cycles
{"matmul_precision":"medium","prefer":"accuracy"}
