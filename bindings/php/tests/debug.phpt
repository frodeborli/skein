--TEST--
var_dump() and print_r() of an Expression show a summary, never the whole graph
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\{Add, Mul};

$x = new Input('x', DType::Float32, [null, 3]);
$e = $x;
for ($i = 0; $i < 20000; $i++) $e = new Mul(new Add($e, 1), $x);
print_r($e);
print_r($x);
print_r(new Input('u'));
print_r((new Add($x, 1.5))[1]);
echo strlen(print_r($e, true)) < 400 ? "small\n" : "huge\n";
echo count((array) $x) >= 0 ? "ok\n" : "";
?>
--EXPECT--
Skein\Mul Object
(
    [op] => mul
    [dtype] => float32
    [shape] => Array
        (
            [0] => ?
            [1] => 3
        )

    [operands] => Array
        (
            [0] => add
            [1] => x
        )

)
Skein\Input Object
(
    [op] => input
    [name] => x
    [dtype] => float32
    [shape] => Array
        (
            [0] => ?
            [1] => 3
        )

)
Skein\Input Object
(
    [op] => input
    [name] => u
    [dtype] => 
    [shape] => unknown rank
)
Skein\Take Object
(
    [op] => take
    [dtype] => float32
    [shape] => Array
        (
            [0] => 3
        )

    [operands] => Array
        (
            [0] => add
            [1] => constant
        )

)
small
ok
