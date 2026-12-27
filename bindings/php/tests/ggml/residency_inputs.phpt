--TEST--
ggml: (residency) a host Tensor a plan on a device reads in run after run (weights, an optimizer's moments a training step takes) becomes resident on the device by itself: the copies a run makes of its inputs drop to the batch's, the Tensor keeps its identity and its values, PHP still reads it; a Tensor that is a new one every run (a batch) stays where it is
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 256 * 256;   // 256 KB: a transfer, not a call
$w = Buffer::fromString(pack('f*', ...array_map(fn($i) => ($i % 7) * 0.5, range(0, $n - 1))))->view(DType::Float32, [256, 256]);   // (host memory, the user never moves it)
$sumw = array_sum(array_map(fn($i) => ($i % 7) * 0.5, range(0, $n - 1)));
$g = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 2.0 + new Input('b', DType::Float32, [256, 256]))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$copies = [];
for ($run = 0; $run < 8; $run++) {
    $b = Buffer::fromString(pack('f*', ...array_fill(0, $n, (float)$run)))->view(DType::Float32, [256, 256]);   // (a new one each run)
    $y = $p->compute($g, ['w' => $w, 'b' => $b])[0]->toArray();   // (a scalar)
    $want = 2 * $sumw + $n * $run;
    echo "run $run: ", abs($y - $want) <= 1e-4 * abs($want) ? 'right' : "WRONG $y vs $want", "\n";
    $copies[$run] = array_values($p->stats($g)['plans'])[0]['backend_info']['run_input_copies'];
}
echo "first run copies both inputs: ", $copies[0] >= 2 ? 'yes' : "no ({$copies[0]})", "\n";
echo "last run copies the batch only: ", $copies[7] === 1 ? 'yes' : "no ({$copies[7]})", "\n";
echo "the weights are on the device: ", $w->buffer->isHostAccessible() ? 'no, host memory' : 'yes', "\n";
echo "the batch is not: ", $b->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
echo "PHP reads the weights: ", $w->toArray()[0][9] === 1.0 ? 'right' : 'WRONG', "\n";
?>
--EXPECT--
run 0: right
run 1: right
run 2: right
run 3: right
run 4: right
run 5: right
run 6: right
run 7: right
first run copies both inputs: yes
last run copies the batch only: yes
the weights are on the device: yes
the batch is not: yes
PHP reads the weights: right
