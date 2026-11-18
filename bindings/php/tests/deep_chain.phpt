--TEST--
A long chain of expressions: built, walked, computed and freed without recursion (regression: the stack overflowed in the destructor)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use Skein\{Add, Mul};

$x = new Input('x', DType::Float32, [2]);
$e = $x;
for ($i = 0; $i < 30000; $i++) $e = $i & 1 ? new Mul($e, 1) : new Add($e, 1);
$g = new Graph(['y' => $e]);
echo implode(',', array_keys($g->inputs)), "\n";
$t = (new Buffer(8))->view(DType::Float32, [2]);
$t[0] = 1.0;
$t[1] = 1.0;
echo json_encode($g->compute(['x' => $t])[0]), "\n";
echo json_encode($e->compute(['x' => $t])), "\n";
unset($g, $e);
echo "freed\n";
// a long chain around a Tensor, and a wide expression
$s = $t;
for ($i = 0; $i < 10000; $i++) $s = new Add($s, $t);
echo json_encode(array_map(fn($v) => $v, $s->compute()->jsonSerialize())), "\n";
unset($s);
echo "freed\n";
?>
--EXPECT--
x
[15001,15001]
[15001,15001]
freed
[10001,10001]
freed
