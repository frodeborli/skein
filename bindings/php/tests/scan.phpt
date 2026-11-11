--TEST--
scan_loop(): a loop over stacked rows means its unrolling (the reference backend runs that): carries, stacked results, reverse, integer rows, values read from outside (a graph input, a captured tensor), and grad() as a reverse scan; errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/scan.inc';
use Buffers\DType;
use Skein\Input;
scan_check('reference', 1e-14);   /* (the gradient of s, read every iteration, adds up in another order) */
$c = new Input('c', DType::Float32, [3]); $x = new Input('x', DType::Float32, [3]);
foreach ([
    'init of another type' => fn() => Skein\scan_loop([$c + $x], [$c], [$x], [new Input('i', DType::Float32, [4])], [new Input('xs', DType::Float32, [5, 3])], 5),
    'rows of another length' => fn() => Skein\scan_loop([$c + $x], [$c], [$x], [new Input('i', DType::Float32, [3])], [new Input('xs', DType::Float32, [4, 3])], 5),
    'a carry of another type' => fn() => Skein\scan_loop([Skein\sum($c)], [$c], [$x], [new Input('i', DType::Float32, [3])], [new Input('xs', DType::Float32, [5, 3])], 5),
    'a parameter that is no input' => fn() => Skein\scan_loop([$c + $x], [$c * 2.0], [$x], [new Input('i', DType::Float32, [3])], [new Input('xs', DType::Float32, [5, 3])], 5),
] as $what => $f) try { $f(); echo "$what: no error\n"; } catch (Throwable $e) { echo "$what: ", get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECTF--
forward: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
reverse: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
init of another type: %s: scan(): the initial value of carry 0 has another type than its parameter
rows of another length: %s: scan(): stacked tensor 0 must be [5, ...the shape of its row parameter]
a carry of another type: %s: scan(): the body's next value of carry 0 has another type than the carry
a parameter that is no input: %s: scan(): the body's parameters must be Inputs (parameter 0 is not)
