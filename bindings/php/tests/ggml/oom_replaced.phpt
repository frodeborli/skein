--TEST--
out of memory (memory round): a device that has less memory free than the placement believed (another process holds it) does not refuse a program
the CPU can run. A compile that ran out of memory (the weights, the graph's values) and a run that did (a result) place the program again with what the
device has free, nothing leaked, and the device is usable again once the memory is back. Before, the placement had 0.96 of the device's total memory to
plan with whatever was free, and gave up with DoesNotFitException after the first failed allocation although ggml-cpu was listed
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) echo 'skip needs ggml-cpu:0'; ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Skein\Project;
$devs = ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0'];
set_error_handler(fn() => true);   // (the placement warns that it placed the program on the CPU)
$stage = fn(Project $p, $g, $in) => implode(',', array_map(fn($s) => $s['target'], $p->placement($g, $in)['stages']));
function cycle(array $devs, callable $stage): void
{
    [$g, $in] = oom_graph(16384);   // values of about 512 MB, weights 64 MB
    $held = oom_hog(160 << 20);
    echo "free ", oom_free() < (200 << 20) ? "little" : "much", "\n";

    // the graph's values do not fit what is free: ggml-cuda is left out, the CPU runs it
    $p = new Project($devs);
    echo "values: ", $p->compute($g, $in)[0]->toArray()[0][0], " on ", $stage($p, $g, $in), "\n";
    echo "again: ", $p->compute($g, $in)[0]->toArray()[0][0], "\n";

    // the weights do not fit either (a 256 MB weight)
    $K = 8192;
    $W = Buffers\Buffer::fromString(str_repeat(pack('f', 0.5), $K * $K))->view(Buffers\DType::Float32, [$K, $K]);
    $g2 = new Skein\Graph(['y' => new Skein\MatMul(new Skein\Input('x', Buffers\DType::Float32, [1, $K]), $W)]);
    $in2 = ['x' => Buffers\Buffer::fromString(str_repeat(pack('f', 1.0), $K))->view(Buffers\DType::Float32, [1, $K])];
    $p2 = new Project($devs);
    echo "weights: ", $p2->compute($g2, $in2)[0]->toArray()[0][0], " on ", $stage($p2, $g2, $in2), "\n";

    // a run that ran out of memory after its compile (a result of 256 MB, made in the run): the same program, placed again
    $g3 = new Skein\Graph(['y' => new Skein\Full([2 ** 13, 2 ** 13], 2.0, Buffers\DType::Float32)]);
    $in3 = [];
    $p3 = new Project($devs);
    $held2 = oom_hog(1 << 20);
    echo "run: ", $p3->compute($g3, $in3)[0]->toArray()[0][0], "\n";
    unset($p, $p2, $p3, $held, $held2, $W, $g, $g2, $g3, $in, $in2, $in3);
    gc_collect_cycles();
}
cycle($devs, $stage);
$one = oom_free();
cycle($devs, $stage);
// nothing is held by the failed attempts: the second round ends with the memory the first one ended with (the allocator keeps its graph buffer)
echo "nothing held: ", abs(oom_free() - $one) <= (32 << 20) ? "yes" : "no: " . round((oom_free() - $one) / 1048576) . " MB", "\n";
$p = new Project($devs);
[$g, $in] = oom_graph(16384);
echo "usable again: ", $p->compute($g, $in)[0]->toArray()[0][0], " on ", $stage($p, $g, $in), "\n";
?>
--EXPECT--
free little
values: 1024 on ggml:ggml-cpu:0
again: 1024
weights: 4096 on ggml:ggml-cpu:0
run: 2
free little
values: 1024 on ggml:ggml-cpu:0
again: 1024
weights: 4096 on ggml:ggml-cpu:0
run: 2
nothing held: yes
usable again: 1024 on ggml:ggml-cuda:0
