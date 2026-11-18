<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* usage: php [-d extension=buffers.so -d extension=buffers_graph.so [-d extension=buffers_graph_test.so]] benchmarks/bench.php [section]
 * sections: build, graph, compute. Prints one TSV line per measurement: name <TAB> ns per operation. run.sh runs it with and without the JIT. */
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};

$section = $argv[1] ?? 'all';
$jit = false;
if (function_exists('opcache_get_status') && ($st = opcache_get_status(false)) && !empty($st['jit']['on'])) {
    $jit = true;
    $free0 = $st['jit']['buffer_free'];
}
fprintf(STDERR, "mode: %s\n", $jit ? 'JIT (tracing)' : 'interpreter');
require __DIR__ . '/loops.php';

function best(string $name, callable $run, int $ops, int $reps = 15): void {   // $run returns the ns it spent
    for ($i = 0; $i < 12; $i++) $run();   // warm-up: the tracing JIT needs many passes
    $best = INF;
    for ($r = 0; $r < $reps; $r++) $best = min($best, $run());
    printf("%s\t%.1f\n", $name, $best / $ops);
}

function tensor(DType $dt, array $shape): Buffers\Tensor { return (new Buffer(max(1, array_product($shape)) * $dt->byteSize()))->view($dt, $shape); }

$f = DType::Float32;
$x = new Input('x', $f, [4, 4]);
$y = new Input('y', $f, [4, 4]);
$ta = tensor($f, [4, 4]); $tb = tensor($f, [4, 4]);
$n = 200000;

if ($section === 'all' || $section === 'build') {
    // one node per call: allocation, dtype/shape inference, and the release of the previous node
    best('add($x, $y)  Inputs',          fn() => bench_call_add_inputs($n, $x, $y), $n);
    best('add($x, 1)  scalar operand',   fn() => bench_call_add_scalar($n, $x), $n);
    best('add($t1, $t2)  Tensors',       fn() => bench_call_tensor($n, $ta, $tb), $n);
    best('$x + $y  operator',            fn() => bench_op_add($n, $x, $y), $n);
    best('$x + 1.5  operator, scalar',   fn() => bench_op_add_scalar($n, $x), $n);
    best('-$x  operator',                fn() => bench_op_neg($n, $x), $n);
    best('sum($x, 1)',                   fn() => bench_call_sum($n, $x), $n);
    best('reshape($x, [-1, 4])',         fn() => bench_call_reshape($n, $x), $n);
    best('slice($x, [[1, 3], [0, null, 2]])', fn() => bench_call_slice($n, $x), $n);
    best('matmul($x, $y)',               fn() => bench_call_matmul($n, $x, $y), $n);
    best('where($c, $x, $y)',            fn() => bench_call_where($n, new Input('c', DType::Bool, [4, 4]), $x, $y), $n);
    best('$x[1]  (one take node)',     fn() => bench_index($n, $x), $n);
}
if ($section === 'all' || $section === 'graph') {
    $m = 1000;
    best("expression of $m nodes (per node)", fn() => bench_chain(200, $m, $x, $y), 200 * $m);
    $e = build_chain($m, $x, $y);
    best("new Graph() over $m nodes (per node)", fn() => bench_graph_new(200, $e), 200 * $m);
}
if ($section === 'all' || $section === 'compute') {
    $in = ['x' => tensor($f, [1])];
    $xs = new Input('x', $f, [1]);
    $e = Skein\add(Skein\mul($xs, 2), 1);
    $g = new Graph(['y' => $e]);
    $r = 200000;
    $g->compute($in); $e->compute($in);
    best('Graph::compute, plan cached (tiny graph)',   fn() => bench_graph_compute($r, $g, $in), $r);
    best('Expression::compute, same object',           fn() => bench_expr_compute($r, $e, $in), $r);
    best('rebuild + Expression::compute (plan by structure)', fn() => bench_expr_rebuild_compute(50000, $xs, $in), 50000);
    best('rebuild with a new scalar each time + compute',   fn() => bench_scalar_compute(50000, $xs, $in), 50000);
    $tens = tensor($f, [1]);
    best('rebuild around a Tensor + compute',          fn() => bench_rebuild_tensor_compute(50000, $tens), 50000);
    if (extension_loaded('skein_test')) {
        $pt = new Skein\Project(backend: 'test');
        $pt->compute($g, $in);
        best('Project::compute on the null test backend (dispatch only)', fn() => bench_project_compute($r, $pt, $g, $in), $r);
    }
}
if ($jit) {
    $st = opcache_get_status(false);
    fprintf(STDERR, "jit buffer used: %d bytes\n", $free0 - $st['jit']['buffer_free']);
    printf("jit_buffer_used\t%d\n", $free0 - $st['jit']['buffer_free']);
}
