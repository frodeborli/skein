--TEST--
Project::stats(): the plans a graph compiled (one per set of outputs computed), their compile time, plan cache hits and runs (a plan's: graphs of the same structure share it)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\Exp;
$a = new Input('a', DType::Float32, [2]);
$g = new Graph(['c' => new Exp($a), 'd' => $a * 2.0]);
$pr = new Skein\Project(backend: 'reference');
echo json_encode($pr->stats($g)), "\n";
$in = ['a' => T(DType::Float32, [2], [1, 2])];
$pr->compute($g, $in); $pr->compute($g, $in); $pr->compute($g, $in, 'd');
$show = fn($x) => array_map(fn($p) => printf("%s %s: %d operations, compiled %s, %d cache hits, %d runs, %s per run\n", $p['backend'], json_encode($p['outputs']), $p['operations'], is_float($p['compile_ms']) || is_int($p['compile_ms']) ? 'yes' : 'no', $p['plan_cache_hits'], $p['runs'], $p['ms_per_run'] >= 0 ? 'ms' : '?'), $pr->stats($x)['plans']);
$show($g);
/* a graph of the same structure finds the plan: the plan's counts (plans are shared) */
$h = new Graph(['c' => new Exp($a), 'd' => $a * 2.0]);
$pr->compute($h, $in);
$show($h);
/* regression (round 23): many outputs with long names made the JSON longer than a fixed buffer, and stats() returned null */
$outs = [];
for ($i = 0; $i < 40; $i++) $outs["model.layers.$i.self_attn.q_proj.weight.with.a.long.name"] = $a * (float)$i;
$m = new Graph($outs);
$pr->compute($m, $in);
echo count($pr->stats($m)['plans'][0]['outputs']), " outputs listed\n";
?>
--EXPECT--
{"metadata":[],"fold_evaluations":0,"fold_loads":0,"fold_swept":0,"plans":[]}
reference ["c","d"]: 4 operations, compiled yes, 0 cache hits, 2 runs, ms per run
reference ["d"]: 3 operations, compiled yes, 0 cache hits, 1 runs, ms per run
reference ["c","d"]: 4 operations, compiled yes, 1 cache hits, 3 runs, ms per run
40 outputs listed
