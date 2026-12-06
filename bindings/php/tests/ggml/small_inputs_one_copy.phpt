--TEST--
ggml: (archs round 6) the small inputs of a run (a batched decode's positions, slots and tokens of its rows: 24 inputs of 4 or 8 bytes) are uploaded with one copy a run, not one each (LFM3 at B=8 made about 26 four-byte copies a step: the device idled between them)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Cast, Concat};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 24;
$parts = [];
for ($i = 0; $i < $n; $i++) $parts[] = new Cast(new Input("r$i", DType::Int64, [1]), DType::Float32);
$g = new Graph(['y' => new Concat($parts, 0)]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 3; $run++) {
    $in = [];
    for ($i = 0; $i < $n; $i++) $in["r$i"] = Buffer::fromString(pack('q', $i * 10 + $run))->view(DType::Int64, [1]);
    $y = $p->compute($g, $in)[0]->toArray();
    echo "run $run: ", $y === array_map(fn($i) => (float)($i * 10 + $run), range(0, $n - 1)) ? 'values right' : 'WRONG', "\n";
}
$c = array_values($p->stats($g)['plans'])[0]['backend_info']['run_input_copies'];
echo "input copies in the last run: ", $c <= 2 ? 'at most 2' : "$c", "\n";
?>
--EXPECT--
run 0: values right
run 1: values right
run 2: values right
input copies in the last run: at most 2
