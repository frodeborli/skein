--TEST--
Round 60: the Project is the runtime. Expressions and Graphs are recipes; a project computes them (attached at the first compute), add() gives a recipe settings of its own over the project's, settings() and explain() say where each value comes from, the default project has no setters, the old APIs are gone; regressions: a weightless graph in a project of its own, the devices string
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Exp, MatMul, Permute};
$x23 = fn() => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
$X = new Input('x', DType::Float32, [2, 3]);
$err = function (callable $f) { try { $f(); return 'no exception'; } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } };

/* the old APIs are gone */
echo 'Context: ', class_exists('Skein\Context') ? 'present' : 'gone', "\n";
foreach (['withBackend', 'withContext', 'withProject', 'config', 'placement', 'stats', 'memory', 'reside'] as $m) if (method_exists(Graph::class, $m)) echo "Graph::$m() is still there\n";
if (method_exists(Skein\Expression::class, 'stats')) echo "Expression::stats() is still there\n";
foreach (['set_matmul_precision', 'get_matmul_precision'] as $f) if (function_exists("Skein\\$f")) echo "Skein\\$f() is still there\n";
if (method_exists(Project::class, 'attach')) echo "Project::attach() is still there\n";

/* Graph::compute() and Expression::compute() are the default project's */
$g = new Graph([new Exp($X)]);
$a = $g->compute(['x' => $x23()])[0]->toArray();
$b = Project::default()->compute($g, ['x' => $x23()])[0]->toArray();
echo 'Graph::compute() = Project::default()->compute(): ', $a === $b ? 'yes' : 'no', "\n";
$e = new Exp($X);
echo 'Expression::compute() = Project::default()->compute(): ', $e->compute(['x' => $x23()])->toArray() === Project::default()->compute($e, ['x' => $x23()])->toArray() ? 'yes' : 'no', "\n";
echo 'runs of g in the default: ', array_sum(array_column(Project::default()->stats($g)['plans'], 'runs')), "\n";

/* the default has no setters */
foreach (['setBudget' => fn() => Project::default()->setBudget('cpu', '1G'), 'setHoldWindow' => fn() => Project::default()->setHoldWindow(1.0),
    'setRunsPerRound' => fn() => Project::default()->setRunsPerRound('graph', 2.0)] as $n => $f)
    echo "default->$n(): ", preg_replace('/^(\S+): .*(the default project does not change).*/', '$1: $2', $err($f)), "\n";

/* implicit attach at the first compute; add() over the project's settings; sources */
$p = new Project(prefer: 'accuracy', backend: 'reference');
$g2 = new Graph(['y' => new MatMul($X, new Permute($X, [1, 0]))]);
echo 'not computed yet, settings: ', json_encode(array_map(fn($s) => $s['source'], array_intersect_key($p->settings($g2), ['prefer' => 1, 'backend' => 1]))), "\n";
$p->compute($g2, ['x' => $x23()]);
echo 'attached by compute(): ', str_contains($p->explain($g2), 'attached when first computed') ? 'yes' : 'no', "\n";
$p->add($g2, name: 'mm', matmulPrecision: 'high', maxBatch: 2);
$s = $p->settings($g2);
foreach (['prefer', 'matmul_precision', 'max_batch', 'deterministic'] as $k) echo "  $k: ", json_encode($s[$k]['value']), ' (', $s[$k]['source'], ")\n";
echo '  explain: ', implode(' | ', array_filter(explode("\n", $p->explain($g2)), fn($l) => str_contains($l, 'matmul_precision') || str_contains($l, 'prefer:'))), "\n";
$p->add($g2, matmulPrecision: '');   // '' removes the recipe's own value
echo '  removed: ', $p->settings($g2)['matmul_precision']['value'], ' (', $p->settings($g2)['matmul_precision']['source'], ")\n";
echo '  still computes: ', json_encode($p->compute($g2, ['x' => $x23()])[0]->toArray()), "\n";
/* a project's stats are its own (counted from the last add(): the recipe's graph with its new settings) */
echo 'runs of g2 in p: ', array_sum(array_column($p->stats($g2)['plans'], 'runs')), "\n";
/* another recipe's add() leaves this one's graph (its batching queue, its counters) */
$p->add(new Graph([new Exp($X)]), name: 'other', maxBatch: 3);
$p->compute($g2, ['x' => $x23()]);
echo 'runs of g2 after another add(): ', array_sum(array_column($p->stats($g2)['plans'], 'runs')), "\n";

/* refused values change nothing; prefer's names */
echo $err(fn() => new Project(prefer: 'fastest')), "\n";
echo $err(fn() => $p->add($g2, prefer: 'balanced')), "\n";
echo 'after the refusal: ', $p->settings($g2)['prefer']['value'], "\n";
echo $err(fn() => $p->add($g2, rank: 'nope')), "\n";

/* the devices string: target[=size|NN%|-size][:compute|overflow], comma-separated */
foreach (['cpu', 'cpu=2G', 'cpu=50%', 'cpu=-1G', 'cpu:overflow', 'cuda:0=lots', 'cpu=101%', 'nope:3', 'cpu:sideways', ''] as $d) {
    $r = $err(fn() => new Project($d));
    echo json_encode($d), ': ', $r === 'no exception' ? 'ok' : preg_replace('/^(\S+): (.{0,90}).*/s', '$1: $2', $r), "\n";
}

/* regression (round 60): a graph of no weights in a project of its own got caps of 1 byte from the arrangement (the "nothing left" of the
 * devices after the one that took a model whole) and did not fit anywhere */
$sim = ['a' => ['kind' => 'cuda', 'memory' => '40M', 'backend' => 'ggml'], 'b' => ['kind' => 'vulkan', 'memory' => '44M', 'backend' => 'ggml']];
$ps = new Project(backend: 'auto', options: ['devices' => ['a', 'b'], 'simulate' => $sim]);
$pl = $ps->placement(new Graph([new Exp($X)]), ['x' => $x23()]);
echo 'weightless graph placed: ', implode(' > ', array_map(fn($s) => $s['device'], $pl['stages'])), "\n";
?>
--EXPECTF--
Context: gone
Graph::compute() = Project::default()->compute(): yes
Expression::compute() = Project::default()->compute(): yes
runs of g in the default: %d
default->setBudget(): Error: the default project does not change
default->setHoldWindow(): Error: the default project does not change
default->setRunsPerRound(): no exception
not computed yet, settings: %s
attached by compute(): yes
  prefer: "accuracy" (new Project())
  matmul_precision: "high" (add())
  max_batch: 2 (add())
  deterministic: true (what prefer implies)
  explain: %s
  removed: %s (what prefer implies)
  still computes: [[14,32],[32,77]]
runs of g2 in p: 1
runs of g2 after another add(): 2
ValueError: new Project(): prefer is 'speed', 'balance' or 'accuracy', not 'fastest'
ValueError: add(): prefer is 'speed', 'balance' or 'accuracy', not 'balanced'
after the refusal: accuracy
ValueError: A rank is 'background', 'normal' or 'interactive', not 'nope'
"cpu": ok
"cpu=2G": ok
"cpu=50%": ok
"cpu=-1G": ok
"cpu:overflow": ok
"cuda:0=lots": ValueError: new Project(devices: ...): 'cuda:0=lots': 'lots' is not a budget %s
"cpu=101%": ValueError: new Project(devices: ...): 'cpu=101%': '101%' is not a budget %s
"nope:3": ValueError: new Project(devices: ...): 'nope:3': No device 'nope:3' %s
"cpu:sideways": ValueError: new Project(devices: ...): 'cpu:sideways': No device 'cpu:sideways' %s
"": ok
weightless graph placed: a
