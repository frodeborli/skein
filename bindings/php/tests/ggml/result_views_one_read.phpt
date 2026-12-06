--TEST--
ggml: (archs round 6) the results that are slices of one small device tensor (a coalesced run's per-call pieces of a batched result: LFM3's 8 rows' tokens a step) are read with one copy, not one each
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Slice};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 8;
$x = new Input('x', DType::Int64, [$n]) + 1;   /* (computed on the device: 8 values) */
$outs = [];
for ($i = 0; $i < $n; $i++) $outs["o$i"] = new Slice($x, [[$i, $i + 1]]);
$g = new Graph($outs);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 3; $run++) {
    $dst = [];   /* (each call's own destination in host memory, as a coalesced run's callers have) */
    for ($i = 0; $i < $n; $i++) $dst["o$i"] = Buffer::fromString(pack('q', -1))->view(DType::Int64, [1]);
    $in = ['x' => Buffer::fromString(pack('q*', ...array_map(fn($i) => $i * 10 + $run, range(0, $n - 1))))->view(DType::Int64, [$n])];
    $p->computeInto($g, $dst, $in);
    $got = array_map(fn($t) => $t->toArray()[0], $dst);
    echo "run $run: ", array_values($got) === array_map(fn($i) => $i * 10 + $run + 1, range(0, $n - 1)) ? 'values right' : 'WRONG ' . json_encode($got), "\n";
}
$c = array_values($p->stats($g)['plans'])[0]['backend_info']['run_result_reads'];
echo "result reads in the last run: ", $c <= 2 ? 'at most 2' : "$c", "\n";
?>
--EXPECT--
run 0: values right
run 1: values right
run 2: values right
result reads in the last run: at most 2
