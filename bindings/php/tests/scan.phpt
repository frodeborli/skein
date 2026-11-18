--TEST--
Scan: a loop over stacked rows means its unrolling (the reference backend runs that): carries, stacked results, reverse, integer rows, values read from outside (a graph input, a captured tensor), and grad() as a reverse scan; errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/scan.inc';
use Buffers\DType;
use Skein\Input;
use Skein\{Scan, Sum};
scan_check('reference', 1e-14);   /* (the gradient of s, read every iteration, adds up in another order) */
$xs = new Input('xs', DType::Float32, [4, 3]);
foreach ([
    'rows of another length' => fn() => new Scan(fn(array $c, callable $row) => [['c' => $c['c'] + $row($xs)], []], ['c' => new Input('i', DType::Float32, [3])], 5),
    'a carry of another type' => fn() => new Scan(fn(array $c, callable $row) => [['c' => new Sum($c['c'])], []], ['c' => new Input('i', DType::Float32, [3])], 5),
    'carries under other keys' => fn() => new Scan(fn(array $c, callable $row) => [['d' => $c['c']], []], ['c' => new Input('i', DType::Float32, [3])], 5),
] as $what => $f) try { $f(); echo "$what: no error\n"; } catch (Throwable $e) { echo "$what: ", get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECTF--
forward: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
reverse: the loss and the gradients of W, h0 and s as unrolled; stacked [3,2]
rows of another length: ValueError: Skein\Scan: a stacked tensor of [5, ...] expected, [4, 3] given
a carry of another type: %s: scan(): the body's next value of carry 0 has another type than the carry
carries under other keys: ValueError: Skein\Scan: the body must return the carries under the keys of $init
