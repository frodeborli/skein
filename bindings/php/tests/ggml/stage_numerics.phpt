--TEST--
ggml: numerics per pipeline stage. A placement over a device with integer products of quantised activations (ggml-cuda, ggml-cpu) and one without (ggml-vulkan, ggml-metal): under 'auto' each stage resolves its own ('mixed' on the first: the activation quantisations kept, each product with its fastest kernel; exact on the second), config()['stages'] says which, a stage's numerics can be pinned, and 'exact' / 'llama.cpp' apply to every stage; B=1 and B=2
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$d = Skein\backends()['ggml'] ?? [];
if (!array_filter($d, fn($x) => str_contains($x, 'vulkan') || str_contains($x, 'metal')) || !array_filter($d, fn($x) => str_contains($x, 'cuda') || str_contains($x, 'cpu'))) die('skip needs a ggml device with integer products and one without'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{quantize, cast, matmul, mul, tanh, sigmoid, add, maximum};

$devs = Skein\backends()['ggml'];
$q = array_values(array_filter($devs, fn($x) => str_contains($x, 'cuda') || str_contains($x, 'cpu')))[0];
$f = array_values(array_filter($devs, fn($x) => str_contains($x, 'vulkan') || str_contains($x, 'metal')))[0];
// blocks of 32 whose first value is 100 and the others 0.3: quantised, the others round to 0 (and the first column's weight is 0): a product of
// 0 when quantised, 0.3 * 62 = 18.6 when exact
$K = 64;
$rows = function (int $B) use ($K) {
    $v = [];
    for ($i = 0; $i < $B * $K; $i++) $v[] = $i % 32 === 0 ? 100.0 : 0.3;
    return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$B, $K]);
};
$wv = [];
for ($k = 0; $k < $K; $k++) for ($n = 0; $n < 32; $n++) $wv[] = $k % 32 === 0 ? 0.0 : 1.0;
$w = Buffer::fromString(pack('g*', ...$wv))->view(DType::Float32, [$K, 32]);
$x = new Input('x', DType::Float32, ['batch', $K]);
$Q = fn($v) => cast(quantize($v), DType::Float32);
$a = tanh(mul(matmul($Q(mul($x, 1.0)), $w), 0.01));                 // stage 0 (pinned by tanh): 0 quantised, tanh(0.186) exact
$b = sigmoid(add(mul(matmul($Q(mul(maximum($x, 0.0), 2.0)), $w), 0.01), $a)); // stage 1 (pinned by maximum and sigmoid): its product 0 quantised, 0.372 exact
$g = (new Graph(['a' => $a, 'b' => $b]))->withBackend('auto', ['devices' => ["ggml:$q", "ggml:$f"], 'placement' => 'pipeline',
    'pins' => ['tanh' => "ggml:$q", 'maximum' => "ggml:$f", 'sigmoid' => "ggml:$f"], 'async_min_ns' => 0]);
$g->config(['numerics' => 'auto']);
$what = function (Graph $g, int $B) use ($rows) {
    [$ta, $tb] = $g->compute(['x' => $rows($B)]);
    $host = fn($t) => array_values(unpack('g*', $t->to(Buffers\CpuDevice::get())->buffer->toString()));
    $out = [];
    foreach ([0, $B - 1] as $r) {
        $av = $host($ta)[$r * 32]; $bv = $host($tb)[$r * 32];
        $p2 = log($bv / (1 - $bv)) - $av;   // the second stage's product (times 0.01)
        $out[] = (abs($av) < 1e-3 ? 'quantised' : 'exact') . '/' . (abs($p2) < 1e-3 ? 'quantised' : 'exact');
    }
    return implode(' ', array_unique($out));
};
$names = fn(Graph $g) => implode(', ', array_map(fn($s) => $s['numerics'] ?? '-', $g->config()['stages']));
foreach ([1, 2] as $B) echo "auto B=$B: ", $what($g, $B), "\n";
echo "stages: ", $names($g), " (on ", implode(', ', array_map(fn($s) => $s['device'] === $q ? 'Q' : 'F', $g->stats()['pipeline']['stages'])), ")\n";
$g->config(['stages' => [0 => ['numerics' => 'exact']]]);
foreach ([1, 2] as $B) echo "stage 0 pinned exact B=$B: ", $what($g, $B), "\n";
echo "stages: ", $names($g), "\n";
$g->config(['stages' => [0 => ['numerics' => null]], 'numerics' => 'llama.cpp']);
foreach ([1, 2] as $B) echo "llama.cpp B=$B: ", $what($g, $B), "\n";
$g->config(['numerics' => 'exact']);
foreach ([1, 2] as $B) echo "exact B=$B: ", $what($g, $B), "\n";
echo "stages: ", $names($g), "\n";
$g->config(['numerics' => 'auto', 'priority' => 'balanced']);
echo "auto, balanced: ", $what($g, 2), "\n";
?>
--EXPECT--
auto B=1: quantised/exact
auto B=2: quantised/exact
stages: mixed, exact (on Q, F)
stage 0 pinned exact B=1: exact/exact
stage 0 pinned exact B=2: exact/exact
stages: exact, exact
llama.cpp B=1: quantised/quantised
llama.cpp B=2: quantised/quantised
exact B=1: exact/exact
exact B=2: exact/exact
stages: exact, exact
auto, balanced: exact/exact
