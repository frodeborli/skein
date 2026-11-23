--TEST--
round 94: Skein\lang\build() builds a SkeinLang script into Expressions of the caller: outputs named as its record, a record argument read by literal key, a Parameter argument kept (grad() by it), a run check returned with its message; a read-only Parameter value is copied
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Input, Parameter, Sum};
$f = fn(array $v, array $s) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$p = new Parameter($f([1, 2, 3, 4, 5, 6], [2, 3]), 'w.a');
$x = new Input('x', DType::Float32, [4, 3]);
$b = Skein\lang\build(__DIR__ . '/inline.skein', ['x' => $x, 'w' => ['a.weight' => $p, 'b' => $f([10, 20], [2])]],
    'skein 1; (x: f32[n, d], w) => { y: x.linear(w["a.weight"]) + w["b"], s: { n: sum(x) } }');
echo implode(',', array_keys($b['outputs'])), ' checks ', count($b['checks']), "\n";
$xv = $f(range(1, 12), [4, 3]);
echo json_encode($b['outputs']['y']->compute(['x' => $xv])->toArray()[0]), ' ', $b['outputs']['s.n']->compute(['x' => $xv])->toArray(), "\n";
$g = Skein\grad(new Sum($b['outputs']['y']), [$p]);
echo json_encode($g[0]->compute(['x' => $xv])->toArray()), "\n";
$c = Skein\lang\build(__DIR__ . '/inline.skein', ['i' => new Input('i', DType::Int64, [2])], 'skein 1; (i: i64[m]) => { y: [5, 6, 7][i] }')['checks'];
echo count($c), ' ', $c[0]['message'], ' at ', $c[0]['line'], ':', $c[0]['column'], "\n";
try { Skein\lang\build(__DIR__ . '/inline.skein', ['x' => 3], 'skein 1; (x) => x'); } catch (TypeError $e) { echo get_class($e), "\n"; }
try { Skein\lang\build(__DIR__ . '/inline.skein', [], 'skein 1; let = ;'); } catch (Throwable $e) { echo str_contains($e->getMessage(), 'parse') ? 'parse error' : $e->getMessage(), "\n"; }
$ro = $f([1, 2], [2])->broadcastTo([2, 2]);   // (a read-only view)
$q = new Parameter($ro);
echo $q->value === $ro ? 'shared' : 'copied', "\n";
?>
--EXPECTF--
y,s.n checks 0
[24,52] 78
[[22,26,30],[22,26,30]]
1 position {value} is out of bounds for length 3 at 1:%d
TypeError
parse error
copied
