--TEST--
out of memory (memory round, cleanup 4): a project's graphs plan with what the card has free when each plan is made: with the card held by another
allocation, none of them runs out of memory there (before cleanup 4: the first ran out once, and the project remembered the free memory it saw then
as the most its graphs planned with, until a graph of the project was released), and a graph made after the card is free again goes there
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) echo 'skip needs ggml-cpu:0'; ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Skein\Project;
if (getenv('OOM_CHILD')) {   // the scenario, run again as a child process with the placement's debug lines on stderr
    set_error_handler(fn() => true);   // (the placement warns that it placed a program on the CPU)
    $devs = ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0'];
    $on = fn(Project $p, $g) => implode(',', array_map(fn($s) => $s['target'], $p->placement($g)['stages']));
    [$g1, $in1] = oom_graph(16384);   // values of about 512 MB
    [$g2, $in2] = oom_graph(12288);   // another graph of the project, about 384 MB
    [$g3, $in3] = oom_graph(8192);    // and a third
    $p = new Project($devs);
    $held = oom_hog(160 << 20);
    echo "first: ", $p->compute($g1, $in1)[0]->toArray()[0][0], " on ", $on($p, $g1), "\n";
    echo "second: ", $p->compute($g2, $in2)[0]->toArray()[0][0], " on ", $on($p, $g2), "\n";
    echo "third: ", $p->compute($g3, $in3)[0]->toArray()[0][0], " on ", $on($p, $g3), "\n";
    // a graph of the project released: what it held is free, the project plans with the card again
    unset($held, $g1, $g2, $g3);
    gc_collect_cycles();
    [$g4, $in4] = oom_graph(8192);
    echo "released: ", $p->compute($g4, $in4)[0]->toArray()[0][0], " on ", $on($p, $g4), "\n";
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
$p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, getenv() + ['OOM_CHILD' => '1', 'SKEIN_PLACE_DEBUG' => '1', 'SKEIN_PROFILE' => 'none']);
$out = stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
proc_close($p);
echo $out;
echo "ran out of memory on the card ", preg_match_all('/placement: out of memory on ggml:ggml-cuda:0/', $err), " time(s)\n";
?>
--EXPECT--
first: 1024 on ggml:ggml-cpu:0
second: 1024 on ggml:ggml-cpu:0
third: 1024 on ggml:ggml-cpu:0
released: 1024 on ggml:ggml-cuda:0
ran out of memory on the card 0 time(s)
