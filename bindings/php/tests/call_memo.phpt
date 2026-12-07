--TEST--
(ternary round 6) a call's bindings and outputs are matched against the last call's by name, not looked up again: calls that differ from the last (other outputs in the same number, the outputs in another order, an input missing and an unknown one given instead, a dimension out of its bounds after calls within them, the bindings in another order) still get their own outputs, the right destinations and their errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input};

$a = new Input('a', DType::Float32, ['n', 2]);
$b = new Input('b', DType::Float32, ['n', 2]);
$g = (new Graph(['sum' => $a + $b, 'diff' => $a - $b, 'twice' => $a * 2.0]))->withDimensions(['n' => [1, 1, 3]]);
$t = fn(array $v) => Tensor::fromArray($v, DType::Float32);
$in = ['a' => $t([[1, 2]]), 'b' => $t([[10, 20]])];
$p = new Skein\Project(backend: 'reference');
$show = fn(array $into) => implode(' ', array_map(fn($k, $v) => "$k=" . json_encode($v->toArray()), array_keys($into), $into));
$d = fn() => ['x' => $t([[0, 0]]), 'y' => $t([[0, 0]])];

[$x, $y] = array_values($d());
$p->computeInto($g, ['sum' => $x, 'diff' => $y], $in);
echo 'sum, diff: ', $show(['sum' => $x, 'diff' => $y]), "\n";
$p->computeInto($g, ['sum' => $x, 'diff' => $y], $in);
[$x, $y] = array_values($d());
$p->computeInto($g, ['diff' => $x, 'sum' => $y], $in);   // the same outputs, the other order
echo 'diff, sum: ', $show(['diff' => $x, 'sum' => $y]), "\n";
[$x, $y] = array_values($d());
$p->computeInto($g, ['twice' => $x, 'sum' => $y], $in);   // another output, the same number
echo 'twice, sum: ', $show(['twice' => $x, 'sum' => $y]), "\n";
[$x, $y] = array_values($d());
$p->computeInto($g, ['sum' => $x, 'diff' => $y], ['b' => $t([[100, 200]]), 'a' => $t([[1, 2]])]);   // the bindings in the other order
echo 'bindings reordered: ', $show(['sum' => $x, 'diff' => $y]), "\n";
try { $p->compute($g, ['a' => $t([[1, 2]]), 'c' => $t([[1, 2]])]); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }   // b missing, c unknown
$p->compute($g, $in);
try { $p->compute($g, ['a' => $t([[1, 2], [3, 4], [5, 6], [7, 8]]), 'b' => $t([[1, 2], [3, 4], [5, 6], [7, 8]])]); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
echo 'after the errors: ', json_encode($p->compute($g, $in)[0]->toArray()), "\n";
?>
--EXPECTF--
sum, diff: sum=[[11,22]] diff=[[-9,-18]]
diff, sum: diff=[[-9,-18]] sum=[[11,22]]
twice, sum: twice=[[2,4]] sum=[[11,22]]
bindings reordered: sum=[[101,202]] diff=[[-99,-198]]
ValueError: Unknown input 'c'
%s: The input 'a' has 4 in dimension 0 ('n'), above the declared maximum of 3 (Graph::withDimensions())
after the errors: [[11,22]]
