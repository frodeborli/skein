--TEST--
Expression::__construct('matmul', ['a' => $a, 'b' => $b], [...]): a class extending Expression built as the operation of that name (the function of Skein\ with those arguments, by position or name); errors for an unknown operation, one of several results, and operands given with an Expression
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Expression, Input};
final class MatMul extends Expression { function __construct($a, $b) { parent::__construct('matmul', ['a' => $a, 'b' => $b]); } }
final class Sm extends Expression { function __construct($x) { parent::__construct('softmax', [$x], ['axis' => 0]); } }
$a = new Input('a', DType::Float32, [2, 2]);
$m = new MatMul($a, $a);
var_dump($m instanceof MatMul, $m->op->value, array_keys((new Skein\Graph([$m]))->inputs));
echo json_encode($m->compute(['a' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [2, 2])])->toArray()), "\n";
echo (new Sm($m))->op->value, "\n";
foreach ([fn() => new class extends Expression { function __construct() { parent::__construct('nope'); } }, fn() => new class extends Expression { function __construct() { parent::__construct('topk', [new Input('x', DType::Float32, [3])], ['k' => 1]); } },
          fn() => new class extends Expression { function __construct() { parent::__construct(new Input('x'), [1]); } }] as $f)
    try { $f(); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }

?>
--EXPECT--
bool(true)
string(6) "matmul"
array(1) {
  [0]=>
  string(1) "a"
}
[[7,10],[15,22]]
softmax
ValueError: Skein\Expression::__construct(): Argument #1 ($op) is not an operation of Skein: no function Skein\nope()
TypeError: Skein\topk() gives array, not one Expression: a class of it cannot be built on it
ValueError: Skein\Expression::__construct(): Argument #2 ($operands) must be empty when an Expression is given (it is already built)
