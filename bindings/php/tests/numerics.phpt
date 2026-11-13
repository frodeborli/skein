--TEST--
The setting 'numerics' (activation quantisations: a cast to Q8_1 read back): unset, as written; 'exact' removes them (bit for bit the graph without them); 'llama.cpp' keeps them; 'auto' keeps them only on a device with integer products of quantised activations under the priority 'fastest' (the reference backend has none: exact), and so does 'mixed' under any priority; per stage; refused values
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{quantize, cast, matmul, mul};

// a block of 32 whose first value is 100 and the others 0.3: quantised (d = 100/127), the others round to 0; the weight of the first column is 0
$K = 64;
$xv = [];
for ($i = 0; $i < 2 * $K; $i++) $xv[] = $i % 32 === 0 ? 100.0 : 0.3;
$x = Buffer::fromString(pack('g*', ...$xv))->view(DType::Float32, [2, $K]);
$wv = [];
for ($k = 0; $k < $K; $k++) for ($n = 0; $n < 4; $n++) $wv[] = $k % 32 === 0 ? 0.0 : 1.0;
$w = Buffer::fromString(pack('g*', ...$wv))->view(DType::Float32, [$K, 4]);
$in = new Input('x', DType::Float32, [2, $K]);
$y = matmul(cast(quantize(mul($in, 1.0)), DType::Float32), $w);
$plain = matmul(mul($in, 1.0), $w);
$v = fn(Graph $g) => round(unpack('g', $g->compute(['x' => $x])[0]->buffer->toString())[1], 4);
$exact = $v((new Graph(['y' => $plain]))->withBackend('reference'));
echo "exact product: $exact\n";
$g = (new Graph(['y' => $y]))->withBackend('reference');
echo "unset: ", $v($g), "\n";
foreach (['exact', 'llama.cpp', 'auto', 'mixed'] as $n) {
    $g->config(['numerics' => $n]);
    echo "$n: ", $v($g), " (config: ", $g->config()['numerics'], ")\n";
}
$g->config(['numerics' => 'llama.cpp', 'priority' => 'accurate']);
echo "llama.cpp, accurate: ", $v($g), "\n";
$g->config(['numerics' => 'exact', 'priority' => null]);
$r = $g->compute(['x' => $x])[0]->buffer->toString() === (new Graph(['y' => $plain]))->withBackend('reference')->compute(['x' => $x])[0]->buffer->toString();
echo "exact is the graph without them, bit for bit: ", $r ? 'yes' : 'no', "\n";
$g->config(['numerics' => null]);
echo "unset again: ", $v($g), " (config: ", json_encode($g->config()['numerics']), ")\n";
// a stage's own (a graph on one device is the one stage of its pipeline: stage 0)
$g->config(['stages' => [0 => ['numerics' => 'exact']]]);
echo "stage 0 exact: ", $v($g), " ", json_encode($g->config()['stages']), "\n";
$g->config(['stages' => [0 => ['numerics' => null]]]);
foreach ([['numerics' => 'fast'], ['stages' => [0 => ['numerics' => 'q8']]]] as $bad) {
    try { $g->config($bad); echo "accepted\n"; } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
}
?>
--EXPECT--
exact product: 18.6
unset: 0
exact: 18.6 (config: exact)
llama.cpp: 0 (config: llama.cpp)
auto: 18.6 (config: auto)
mixed: 18.6 (config: mixed)
llama.cpp, accurate: 0
exact is the graph without them, bit for bit: yes
unset again: 0 (config: null)
stage 0 exact: 18.6 [{"numerics":"exact"}]
numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not 'fast'
numerics is 'exact', 'llama.cpp', 'mixed' or 'auto', not 'q8'
