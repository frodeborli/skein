--TEST--
Graph::stats(): the plans a graph compiled (one per set of outputs computed), their compile time, plan cache hits and runs (a plan's: graphs of the same structure share it)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};
$a = new Input('a', DType::Float32, [2]);
$g = (new Graph(['c' => Skein\exp($a), 'd' => $a * 2.0]))->withBackend('reference');
echo json_encode($g->stats()), "\n";
$in = ['a' => T(DType::Float32, [2], [1, 2])];
$g->compute($in); $g->compute($in); $g->compute($in, 'd');
$show = fn($x) => array_map(fn($p) => printf("%s %s: %d operations, compiled %s, %d cache hits, %d runs, %s per run\n", $p['backend'], json_encode($p['outputs']), $p['operations'], is_float($p['compile_ms']) || is_int($p['compile_ms']) ? 'yes' : 'no', $p['plan_cache_hits'], $p['runs'], $p['ms_per_run'] >= 0 ? 'ms' : '?'), $x->stats()['plans']);
$show($g);
/* a graph of the same structure finds the plan: the plan's counts (plans are shared) */
$h = (new Graph(['c' => Skein\exp($a), 'd' => $a * 2.0]))->withBackend('reference');
$h->compute($in);
$show($h);
/* regression (round 23): many outputs with long names made the JSON longer than a fixed buffer, and stats() returned null */
$outs = [];
for ($i = 0; $i < 40; $i++) $outs["model.layers.$i.self_attn.q_proj.weight.with.a.long.name"] = $a * (float)$i;
$m = (new Graph($outs))->withBackend('reference');
$m->compute($in);
echo count($m->stats()['plans'][0]['outputs']), " outputs listed\n";
?>
--EXPECT--
{"metadata":[],"plans":[]}
reference ["c","d"]: 4 operations, compiled yes, 0 cache hits, 2 runs, ms per run
reference ["d"]: 3 operations, compiled yes, 0 cache hits, 1 runs, ms per run
reference ["c","d"]: 4 operations, compiled yes, 1 cache hits, 3 runs, ms per run
40 outputs listed
