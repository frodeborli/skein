--TEST--
composite(): a named composite defined in PHP runs through its decomposition; attributes, outputs, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{composite, add, mul};

function T(array $v) { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, [count($v)]); }
$x = new Input('x', DType::Float32, [null]);
$calls = 0;
$scale_shift = function (array $ops, array $attrs) use (&$calls) {
    $calls++;
    return [add(mul($ops[0], $attrs['scale']), $attrs['shift']), mul($ops[0], 0.5)];
};
[$y, $half] = composite('scale_shift', [$x], ['scale' => 3.0, 'shift' => 1.0], [[DType::Float32, [null]], [DType::Float32, [null]]], $scale_shift);
echo get_class($y), ' ', $y->dtype->name, "\n";
$g = (new Graph(['y' => $y, 'h' => $half]))->withBackend('reference');
[$a, $b] = $g->compute(['x' => T([1, 2])]);
echo json_encode([$a->jsonSerialize(), $b->jsonSerialize()]), "\n";
// composes with primitives; a second graph with other attributes
[$y2] = composite('scale_shift', [$x], ['scale' => 2.0, 'shift' => 0.0], [[DType::Float32, [null]], [DType::Float32, [null]]], $scale_shift);
echo json_encode((new Graph(['z' => add($y, $y2)]))->withBackend('reference')->compute(['x' => T([1, 2])])[0]->jsonSerialize()), "\n";
echo json_encode($y->inputs[0]->attributes['attributes'] ?? null), ' ', $y->op->value, "\n";
// errors
try { composite('bad', [$x], [], [[DType::Float32, [null]]], fn($o, $a) => []); (new Graph(['y' => composite('bad2', [$x], [], [[DType::Float32, [null]]], fn($o, $a) => [])[0]]))->withBackend('reference')->compute(['x' => T([1])]); } catch (Throwable $e) { echo get_class($e), "\n"; }
try { composite('bad', [$x], [], [], fn() => []); } catch (ValueError $e) { echo "ValueError\n"; }
try { composite('bad', ['nope'], [], [[DType::Float32, [null]]], fn() => []); } catch (TypeError $e) { echo "TypeError\n"; }
?>
--EXPECT--
Skein\Expression Float32
[[4,7],[0.5,1]]
[6,11]
{"scale":3,"shift":1} external_output
Error
ValueError
TypeError
