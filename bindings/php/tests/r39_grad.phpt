--TEST--
grad(): the gradient of prod() where the reduced slice has zeros is the product of the others (it was y / x: NaN at a zero, and 0 instead of the product of the others at a single zero)
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\{Prod, Sum};

$x = Buffer::fromString(pack('g*', 1.5, 0, 2, -1, 0.5, 3, 0, 0, 2))->view(DType::Float32, [3, 3]);
$X = new Input('x', DType::Float32, [3, 3]);
[$g] = Skein\grad(new Sum(new Prod($X, 1)), [$X]);
echo json_encode(array_values(unpack('g*', $g->compute(['x' => $x])->buffer->toString()))), "\n";
[$g] = Skein\grad(new Prod($X, null), [$X]);
echo json_encode(array_values(unpack('g*', $g->compute(['x' => $x])->buffer->toString()))), "\n";
?>
--EXPECT--
[0,3,0,1.5,-3,-0.5,0,0,0]
[0,0,0,0,0,0,0,0,0]
