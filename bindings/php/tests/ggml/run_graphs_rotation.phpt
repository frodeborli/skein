--TEST--
ggml-cuda, SKEIN_GGML_RUN_GRAPHS=1: a loop whose buffers rotate through three (the deferred runs' pool: a result into one, read from the next) replays its CUDA graphs once each is made: the graphs kept are as many as the period, and no capture comes after the warm-up
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_GGML_RUN_GRAPHS=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, MatMul, Tanh};

$n = 64;
$dev = new Skein\ggml\Device('ggml-cuda:0');
$w = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$x = new Input('x', DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $w))]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$start = Buffer::fromString(pack('f*', ...array_map(fn($i) => cos($i * 0.11), range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$bufs = [$start->to($dev), Buffer::fromString(str_repeat("\0", 4 * $n * $n))->view(DType::Float32, [$n, $n])->to($dev), Buffer::fromString(str_repeat("\0", 4 * $n * $n))->view(DType::Float32, [$n, $n])->to($dev)];
$caps = $reps = [];
for ($s = 0; $s < 36; $s++) {
    $p->computeInto($g, ['y' => $bufs[($s + 1) % 3]], ['x' => $bufs[$s % 3]]);
    if ($s === 17 || $s === 35) {
        $pl = $p->stats($g)['plans'];
        $caps[$s] = array_sum(array_map(fn($q) => $q['backend_info']['run_graph_captures'] ?? 0, $pl));
        $reps[$s] = array_sum(array_map(fn($q) => $q['backend_info']['run_graph_replays'] ?? 0, $pl));
    }
}
echo "graphs captured by step 17, by step 35: ", $caps[17] <= 4 ? 'a few' : $caps[17], " ", $caps[35] === $caps[17] ? 'the same' : "{$caps[17]} -> {$caps[35]}", "\n";
echo "the steps after that replay: ", $reps[35] - $reps[17] === 18 ? 'all 18' : ($reps[35] - $reps[17]), "\n";
?>
--EXPECT--
graphs captured by step 17, by step 35: a few the same
the steps after that replay: all 18
