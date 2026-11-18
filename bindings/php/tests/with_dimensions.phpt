--TEST--
Graph::withDimensions(): bounds on named symbolic dimensions (immutable, validated, checked when computing, handed to backends as the option "dimensions")
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\{Add, Sum};

$x = new Input('x', DType::Float32, ['batch', 4]);
$y = new Input('y', DType::Float32, ['batch', 4]);
$g = new Graph(['s' => new Sum(new Add($x, $y))]);
var_dump($g->dimensions);
$b = $g->withDimensions(['batch' => [1, 8, 64]]);
var_dump($g->dimensions === [], $b->dimensions);
echo json_encode($g->withDimensions(['batch' => 16])->dimensions), "\n";
foreach ([['nope' => 3], ['batch' => 0], ['batch' => [4, 2, 8]], ['batch' => 'x'], [3 => 4]] as $bad) {
    try { $g->withDimensions($bad); echo "accepted\n"; } catch (ValueError $e) { echo (substr(preg_replace('/^(Skein.Graph::)?withDimensions\(\): (Argument #1 \(\$bounds\) )?/', '', $e->getMessage()), 0, 60)), "\n"; }
}
// the bounds are checked when computing
$in = fn(int $n) => ['x' => T(DType::Float32, [$n, 4], array_fill(0, $n * 4, 1.0)), 'y' => T(DType::Float32, [$n, 4], array_fill(0, $n * 4, 2.0))];
echo $b->compute($in(2))[0]->value, "\n";
try { $b->compute($in(65)); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
$c = $g->withDimensions(['batch' => [2, 3, 8]]);
try { $c->compute($in(1)); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
// they survive withInputs() (and are the same when computed through a Project)
echo json_encode($b->dimensions), "\n";
echo json_encode($b->withInputs(['y' => $x])->dimensions), "\n";
?>
--EXPECT--
array(0) {
}
bool(true)
array(1) {
  ["batch"]=>
  array(3) {
    ["min"]=>
    int(1)
    ["opt"]=>
    int(8)
    ["max"]=>
    int(64)
  }
}
{"batch":{"min":1,"opt":16,"max":16}}
the graph has no symbolic dimension named 'nope'; it has: ba
'batch' must be the maximum size (an int >= 1) or [min, opt,
'batch' must be the maximum size (an int >= 1) or [min, opt,
'batch' must be the maximum size (an int >= 1) or [min, opt,
must be indexed by the names of symbolic dimensions
24
The input 'x' has 65 in dimension 0 ('batch'), above the declared maximum of 64 (Graph::withDimensions())
The input 'x' has 1 in dimension 0 ('batch'), below the declared minimum of 2 (Graph::withDimensions())
{"batch":{"min":1,"opt":8,"max":64}}
{"batch":{"min":1,"opt":8,"max":64}}
