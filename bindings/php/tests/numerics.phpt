--TEST--
The setting 'numerics' (activation quantisations: a cast to Q8_1 read back): unset, as written; 'exact' removes them (bit for bit the graph without them); 'llama.cpp' keeps them; 'auto' keeps them only on a device with integer products of quantised activations under prefer 'speed' (the reference backend has none: exact), and so does 'mixed' under any priority; per stage; refused values
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Cast, MatMul, Mul};

// a block of 32 whose first value is 100 and the others 0.3: quantised (d = 100/127), the others round to 0; the weight of the first column is 0
$K = 64;
$xv = [];
for ($i = 0; $i < 2 * $K; $i++) $xv[] = $i % 32 === 0 ? 100.0 : 0.3;
$x = Buffer::fromString(pack('g*', ...$xv))->view(DType::Float32, [2, $K]);
$wv = [];
for ($k = 0; $k < $K; $k++) for ($n = 0; $n < 4; $n++) $wv[] = $k % 32 === 0 ? 0.0 : 1.0;
$w = Buffer::fromString(pack('g*', ...$wv))->view(DType::Float32, [$K, 4]);
$in = new Input('x', DType::Float32, [2, $K]);
$y = new MatMul(new Cast(new Cast(new Mul($in, 1.0), 'q8_1'), DType::Float32), $w);
$plain = new MatMul(new Mul($in, 1.0), $w);
$pr = new Skein\Project(backend: 'reference');
$v = fn(Graph $g, ?Skein\Project $p = null) => round(unpack('g', ($p ?? $pr)->compute($g, ['x' => $x])[0]->buffer->toString())[1], 4);
$gp = new Graph(['y' => $plain]);
$exact = $v($gp);
echo "exact product: $exact\n";
$g = new Graph(['y' => $y]);
echo "unset: ", $v($g), "\n";
foreach (['exact', 'llama.cpp', 'auto', 'mixed'] as $n) {
    $pr->add($g, numerics: $n);
    echo "$n: ", $v($g), " (setting: ", $pr->settings($g)['numerics']['value'], ")\n";
}
$pr->add($g, numerics: 'llama.cpp', prefer: 'accuracy');
echo "llama.cpp, accurate: ", $v($g), "\n";
$pr->add($g, numerics: 'exact');
$r = $pr->compute($g, ['x' => $x])[0]->buffer->toString() === $pr->compute($gp, ['x' => $x])[0]->buffer->toString();
echo "exact is the graph without them, bit for bit: ", $r ? 'yes' : 'no', "\n";
// (add() changes what is given; unset again: a project that never set it)
$pr2 = new Skein\Project(backend: 'reference');
echo "unset again: ", $v($g, $pr2), " (setting: ", json_encode($pr2->settings($g)['numerics']['value'] ?? null), ")\n";
// a stage's own (a graph on one device is the one stage of its pipeline: stage 0)
$pr2->add($g, stages: [0 => ['numerics' => 'exact']]);
echo "stage 0 exact: ", $v($g, $pr2), "\n";
foreach ([['numerics' => 'fast'], ['stages' => [0 => ['numerics' => 'q8']]]] as $bad) {
    try { $pr2->add($g, ...$bad); echo "accepted\n"; } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
}
?>
--EXPECT--
exact product: 18.6
unset: 0
exact: 18.6 (setting: exact)
llama.cpp: 0 (setting: llama.cpp)
auto: 18.6 (setting: auto)
mixed: 18.6 (setting: mixed)
llama.cpp, accurate: 0
exact is the graph without them, bit for bit: yes
unset again: 0 (setting: null)
stage 0 exact: 18.6
add(): numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not 'fast'
add(): numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not 'q8'
