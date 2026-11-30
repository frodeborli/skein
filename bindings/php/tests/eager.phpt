--TEST--
Debugging: Skein\eager() (expressions computed as they are made, Graph::compute one operation at a time, the same values), Skein\tap() and Graph::withTaps() / labels(), Graph::eager()'s callback, Graph::findNonFinite()
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
require __DIR__ . '/helpers.inc';
use Skein\{Graph, Input};
use Skein\{Exp, Log, Sqrt};
$t = Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4]);
$x = new Input('x', DType::Float32, [4]);
$y = Skein\tap(new Exp($x) * 2.0, 'twice_exp');
$z = new Log($y - 2.0);
echo "lazy: $z\n";
var_dump(Skein\eager('reference', ['x' => $t]));
$w = new Sqrt($x) + 1.0;
echo "eager: $w\n";
echo json_encode($w->value()->toArray()), "\n";
$g = new Graph(['z' => $z]);
$eager = $g->compute(['x' => $t])[0]->toArray();
var_dump(Skein\eager(false));
$compiled = $g->compute(['x' => $t])[0]->toArray();
echo 'eager and compiled: ', near($eager, $compiled, 1e-5) ? 'the same' : 'different', "\n";   // (eager on the reference backend, compiled on the default project's device: exp and log within their contract)
$g->eager(['x' => $t], function (?string $label, string $op, $v) { echo "  $op", $label ? " [$label]" : '', ': ', json_encode(array_map(fn($a) => round($a, 4), $v->toArray())), "\n"; });
echo json_encode($g->labels()), "\n";
$r = $g->withTaps(['twice_exp'])->compute(['x' => $t]);
echo count($r), ' results, the output the same: ', $r[0]->toArray() === $compiled ? 'yes' : 'no', "\n";
try { $g->withTaps(['nope']); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
$bad = new Log(Skein\tap($x - 2.5, 'layer.0.shift')) * 3.0;
$f = (new Graph(['o' => Skein\tap($bad + 1.0, 'layer.0.out')]))->findNonFinite(['x' => $t]);
printf("%s: %s in %s; its operand %s [%g, %g]; %d of %d not finite\n", $f['found'] ? 'found' : 'none', $f['op'], $f['module'], $f['operands'][0]['label'], $f['operands'][0]['min'], $f['operands'][0]['max'], $f['value']['nonfinite'], $f['value']['elements']);
echo json_encode((new Graph(['o' => $z]))->findNonFinite(['x' => $t])['found']), "\n";
?>
--EXPECT--
lazy: Skein\Expression(log) (an input without a value: Skein\eager() binds them)
bool(false)
eager: Skein\Expression(add) [2.0,2.4142136573791504,2.732050895690918,3.0]
[2,2.4142136573791504,2.732050895690918,3]
string(9) "reference"
eager and compiled: the same
  exp: [2.7183,7.3891,20.0855,54.5981]
  mul [twice_exp]: [5.4366,14.7781,40.1711,109.1963]
  sub: [3.4366,12.7781,38.1711,107.1963]
  log: [1.2345,2.5477,3.6421,4.6747]
["twice_exp"]
2 results, the output the same: yes
ValueError: No value of the graph is labelled 'nope' (Skein\tap(); Graph::labels() lists them)
found: log in layer.0.out; its operand layer.0.shift [-1.5, 1.5]; 2 of 4 not finite
false
