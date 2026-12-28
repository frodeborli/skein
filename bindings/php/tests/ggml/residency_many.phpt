--TEST--
ggml: (residency) a step that reads a few hundred host Tensors, each small beside the step (a model's parameters and moments), makes them resident: what the run spends crossing the link is all of them together, not each one beside the run (a chess step on a 3090: 454 tensors, 650 MB, each under a tenth of the step's time, 260 ms against 97 ms resident)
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
$k = 256; $n = 128 * 128;   // 256 tensors of 64 KB
$ws = [];
$acc = new Input('b', DType::Float32, [128, 128]);
for ($i = 0; $i < $k; $i++) {
    $ws[$i] = Buffer::fromString(pack('f*', ...array_fill(0, $n, 1.0)))->view(DType::Float32, [128, 128]);
    $acc = $acc + new Input("w$i", DType::Float32, [128, 128]);
}
$g = new Graph(['y' => new Sum($acc)]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$copies = [];
for ($run = 0; $run < 10; $run++) {
    $b = Buffer::fromString(pack('f*', ...array_fill(0, $n, (float)$run)))->view(DType::Float32, [128, 128]);   // (a new one each run)
    $in = ['b' => $b];
    foreach ($ws as $i => $w) $in["w$i"] = $w;
    $y = $p->compute($g, $in)[0]->toArray();
    $want = $n * ($k + $run);
    echo "run $run: ", abs($y - $want) <= 1e-4 * $want ? 'right' : "WRONG $y vs $want", "\n";
    $copies[$run] = array_values($p->stats($g)['plans'])[0]['backend_info']['run_input_copies'];
}
$res = count(array_filter($ws, fn($w) => !$w->buffer->isHostAccessible()));
echo "the first run copies them all: ", $copies[0] > $k ? 'yes' : "no ({$copies[0]})", "\n";
echo "the last run copies the batch only: ", $copies[9] <= 2 ? 'yes' : "no ({$copies[9]})", "\n";
echo "most are on the device: ", $res >= $k * 0.9 ? 'yes' : "no ($res of $k)", "\n";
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
run 8: right
run 9: right
the first run copies them all: yes
the last run copies the batch only: yes
most are on the device: yes
 