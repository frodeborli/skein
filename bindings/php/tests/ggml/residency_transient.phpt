--TEST--
ggml: (residency) what making a weight resident costs is once: the plan that updates it in place is compiled once and its graphs captured once (at most two: the buffers the step rotates), and every step after replays them
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_GGML_RUN_GRAPHS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Tanh, Project};

$n = 64;
$w = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$x = Buffer::fromString(pack('f*', ...array_map(fn($i) => cos($i * 0.11) / 4, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$wi = new Input('w', DType::Float32, [$n, $n]);
$xi = new Input('x', DType::Float32, [$n, $n]);
$g = new Graph(['w' => new Tanh(new MatMul($xi, $wi)) * 0.5 + $wi * 0.5, 'loss' => new Skein\Sum(new MatMul($xi, $wi))]);   // (the weight updated in place)
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$plans = $caps = [];
for ($step = 0; $step < 24; $step++) {
    $p->computeInto($g, ['w' => $w], ['w' => $w, 'x' => $x]);
    if ($step === 5 || $step === 23) {
        $s = $p->stats($g)['plans'];
        $plans[$step] = count($s);
        $caps[$step] = array_sum(array_map(fn($pl) => $pl['backend_info']['run_graph_captures'] ?? 0, $s));
    }
}
echo "the weight is resident: ", Skein\resident($w) ? 'yes' : 'no', "\n";
echo "plans made by step 5, by step 23: ", $plans[5], " ", $plans[23], "\n";
echo "graphs captured by step 5, by step 23: ", $caps[5], " ", $caps[23], "\n";
echo "no plan compiled and no graph captured from step 5 to 23: ", $plans[23] === $plans[5] && $caps[23] === $caps[5] ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the weight is resident: yes
plans made by step 5, by step 23: 1 1
graphs captured by step 5, by step 23: 2 2
no plan compiled and no graph captured from step 5 to 23: yes
