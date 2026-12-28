--TEST--
ggml: a placed plan that is the whole program on a device takes a host input (a batch, a new one every step) as it is, and stays on the whole-program path (in-place state, CUDA graphs): the stage's own copy of the input (a copy_any from pageable memory) took it off
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum, MatMul};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$k = 1024;   // a 4 MB batch, multiplied by itself: work for a device
$x = new Input('x', DType::Float32, [$k, $k]);
$g = new Graph(['y' => new Sum(new MatMul($x, $x))]);
$p = new Project(backend: 'ggml', options: ['devices' => ["ggml:$gpu" => 2048 * 1048576, 'reference:cpu']]);
$whole = [];
for ($run = 0; $run < 4; $run++) {
    $b = Buffer::fromString(pack('f*', ...array_fill(0, $k * $k, 0.5 + $run)))->view(DType::Float32, [$k, $k]);   // (new each run)
    $y = $p->compute($g, ['x' => $b])[0]->toArray();
    $want = (0.5 + $run) ** 2 * $k * $k * $k;
    echo "run $run: ", abs($y - $want) <= 1e-3 * $want ? 'right' : "WRONG $y vs $want", "\n";
    $plan = array_values($p->stats($g)['plans'])[0];
    $whole[$run] = $plan['whole_program_runs'] ?? -1;
}
echo "the plan is on the device: ", str_contains(json_encode($p->placement($g)), $gpu) ? 'yes' : 'NO ' . json_encode($p->placement($g)), "\n";
echo "every run after the first took the whole-program path: ", $whole[3] >= 3 ? 'yes' : "no (" . json_encode($whole) . ")", "\n";
?>
--EXPECT--
run 0: right
run 1: right
run 2: right
run 3: right
the plan is on the device: yes
every run after the first took the whole-program path: yes
