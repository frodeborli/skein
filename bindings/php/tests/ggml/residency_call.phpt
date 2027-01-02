--TEST--
ggml: (residency) a prepared Call whose input is made resident after a run: the run after reads the tensor's new buffer (the Call's list of buffers named the host buffer the promotion freed: a read of freed memory, ASan in the split tests)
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
$n = 256 * 256;
$w = Buffer::fromString(pack('f*', ...array_map(fn($i) => ($i % 7) * 0.5, range(0, $n - 1))))->view(DType::Float32, [256, 256]);   // (host memory: made resident after a few runs)
$sumw = array_sum(array_map(fn($i) => ($i % 7) * 0.5, range(0, $n - 1)));
$b = Buffer::fromString(pack('f*', ...array_fill(0, $n, 1.0)))->view(DType::Float32, [256, 256]);
$y = Buffer::fromString(pack('f', 0.0))->view(DType::Float32, []);
$g = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 2.0 + new Input('b', DType::Float32, [256, 256]))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$call = $p->prepare($g, ['y' => $y], ['w' => $w, 'b' => $b]);
$bad = 0;
for ($run = 0; $run < 8; $run++) {
    $call->run();
    $got = $y->toArray();
    if (abs($got - (2 * $sumw + $n)) > 1e-4 * (2 * $sumw + $n)) { $bad++; echo "run $run: WRONG $got\n"; }
}
echo $bad ? "" : "every run: right\n";
echo "the weights are on the device: ", Skein\resident($w) ? 'yes' : 'no, host memory', "\n";
echo "PHP reads the weights: ", $w->toArray()[0][9] === 1.0 ? 'right' : 'WRONG', "\n";
?>
--EXPECT--
every run: right
the weights are on the device: yes
PHP reads the weights: right
