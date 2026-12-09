--TEST--
ggml: (ternary round 12, issue #7) a graph on one device: decode steps and prompts' pieces take turns. Three prompt calls (8, 9 and 10 tokens a row: none composes with another) queue behind a prompt's pass with four sequences' decode steps (a token a row); the decode rows run before the prompts that came earlier, and between two decode steps one prompt pass runs at most; three prompts of 8 tokens, which compose, run one at a time while the sequences decode (first come, first served, every prompt ran before the first decode step: 16 sequences decoding while prompts came had tokens 1.6 to 2.7 s apart at p99)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
use function Skein\setup_async;

$n = 16;
$x = new Input('x', DType::Float32, ['batch', 'seq', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $m))]);
$in = fn(int $k, int $t) => Buffer::fromString(pack('f*', ...array_map(fn($i) => cos($k + $i), range(1, $t * $n))))->view(DType::Float32, [1, $t, $n]);
$scenario = function (array $sizes) use ($g, $in) {
    $p = new Project(backend: 'ggml', maxBatch: 16, options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=30000', 'async_min_ns' => 0]);
    foreach ([1, 8, 9, 10, 11] as $t) $p->compute($g, ['x' => $in(0, $t)]);   /* (compiled before) */
    $log = [];
    $fibers = [];
    $fibers[] = new Fiber(function () use ($p, $g, $in, &$log) { $p->compute($g, ['x' => $in(1, 11)]); $log[] = 'P'; });   /* (the pass the others queue behind) */
    foreach ($sizes as $k => $t) $fibers[] = new Fiber(function () use ($p, $g, $in, $k, $t, &$log) { $p->compute($g, ['x' => $in($k + 2, $t)]); $log[] = 'P'; });
    for ($k = 0; $k < 4; $k++) $fibers[] = new Fiber(function () use ($p, $g, $in, $k, &$log) { for ($s = 0; $s < 4; $s++) { $p->compute($g, ['x' => $in($k + $s, 1)]); $log[] = "D$s"; } });
    $streams = [];
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
    }
    /* the order: a step's four rows logged together; per decode step, the prompt passes that ended since the step before */
    $between = []; $prompts = 0; $last = null;
    foreach ($log as $e) {
        if ($e === 'P') { $prompts++; continue; }
        if ($e !== $last) { $between[] = $prompts; $prompts = 0; $last = $e; }
    }
    echo "prompts of ", implode(', ', $sizes), " tokens: decode steps ", count($between), "; prompt passes before each: ", implode(' ', $between), "; after the last: $prompts; ";
    echo "decode rows run before earlier prompts: ", ($p->stats($g)['batching']['decode_first'] ?? 0) > 0 ? 'yes' : 'no', "\n";
};
setup_async(fn($s) => Fiber::suspend($s));
$scenario([8, 9, 10]);
$scenario([8, 8, 8]);
?>
--EXPECT--
prompts of 8, 9, 10 tokens: decode steps 4; prompt passes before each: 1 1 1 1; after the last: 0; decode rows run before earlier prompts: yes
prompts of 8, 8, 8 tokens: decode steps 4; prompt passes before each: 1 1 1 1; after the last: 0; decode rows run before earlier prompts: yes
