--TEST--
Skein\Context in a reference cycle: the cycle collector frees it without touching freed memory (get_gc returned the object's own settings table, which the collector marks as an array of its own: a resumed Trainer's optimizer context corrupted the heap)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Skein\Context;
final class Holder { public $context; public $self; }
for ($i = 0; $i < 2000; $i++) {
    $h = new Holder();
    $h->self = $h;   // a cycle the Context is part of
    $h->context = Context::fromResolved(['priority' => 'balanced', 'matmul_precision' => 'highest', 'deterministic' => true, 'fused_kernels' => true]);
    $w = new Holder();   // a cycle through the Context: its waiter holds the object that holds it
    $w->context = new Context(options: ['a' => [1, 2]], waiter: function () use ($w) { return $w; });
    unset($h, $w);
    if ($i % 100 === 99) gc_collect_cycles();
}
$n = gc_collect_cycles();
$s = gc_status();
echo $s['collected'] >= 4000 ? "collected the cycles\n" : "collected {$s['collected']}\n";
$c = (new Context(priority: 'accurate'))->withMatmulPrecision('medium');
echo json_encode($c->toArray()), "\n";
?>
--EXPECT--
collected the cycles
{"priority":"accurate","matmul_precision":"medium"}
