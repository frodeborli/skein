<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* tools/diffops/run.php <out dir> <target>... : every case of cases.php, forward and gradient, on each target ('reference', 'ggml-cuda:0',
 * 'pjrt' ...), the values written for oracle.py to check (torch, Float64). Per case: case.json (the operation, its attributes, the inputs and
 * cotangents as files of Float64 values, per target its status, the backend each plan ran on, the results' dtypes and shapes) and the values.
 * A target that cannot run a case says why (status 'error' and the message): that is the case's status in the coverage matrix, never a silent
 * fallback (each plan's backend is checked against the target's). Seeded: the same cases and values on every run. */
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input};
use Skein\{Add, Cast, Mul, Sum};

require (getenv('SKEIN_STD') ?: __DIR__ . '/../../bindings/php/skein-std') . '/vendor/autoload.php';
require __DIR__ . '/cases.php';

[$_, $out] = $argv;
$targets = array_slice($argv, 2);
@mkdir($out, 0777, true);

function dt(string $n): DType { return constant(DType::class . "::$n"); }
function isfloat(DType $d): bool { return in_array($d->name, ['Float64', 'Float32', 'Float16', 'BFloat16', 'Complex64', 'Complex128'], true); }
function iscomplex(DType $d): bool { return in_array($d->name, ['Complex64', 'Complex128'], true); }

/** contiguous strides (elements) of a shape */
function cstrides(array $shape): array
{
    $s = []; $m = 1;
    for ($k = count($shape) - 1; $k >= 0; $k--) { $s[$k] = $m; $m *= max(1, $shape[$k]); }
    ksort($s);
    return $s;
}

/** values of a kind: n (about -2 .. 2), pos (0.1 .. 3), unit (-0.95 .. 0.95), prob (0.02 .. 0.98), nz (|x| 0.25 .. 2), int (-9 .. 9), nzint (±1 .. ±5), b22 (2^22 - 6 .. 2^22), b24 (odd, 2^24 - 5 .. 2^24 + 7), uint (0 .. 15), bool, sparse (half zeros, the others -2 .. 2 in steps of 0.5), idx:N (-N .. N-1), distinct (a permutation, scaled), shift (0 .. 7) */
function values(string $kind, int $n): array
{
    $u = fn() => mt_rand() / mt_getrandmax();
    $v = [];
    if ($kind === 'distinct') { $v = range(0, $n - 1); shuffle($v); return array_map(fn($x) => ($x - $n / 2) * 0.37, $v); }
    for ($i = 0; $i < $n; $i++) $v[] = match (true) {
        $kind === 'n' => ($u() - 0.5) * 4,
        $kind === 'pos' => 0.1 + $u() * 2.9,
        $kind === 'nz' => (mt_rand(0, 1) ? 1 : -1) * (0.25 + $u() * 1.75),
        $kind === 'int' => mt_rand(-9, 9),
        $kind === 'uint' => mt_rand(0, 15),
        $kind === 'bool' => mt_rand(0, 1),
        $kind === 'sparse' => mt_rand(0, 1) ? 0 : mt_rand(-4, 4) * 0.5,   /* (half of them zeros: nonzero) */
        $kind === 'shift' => mt_rand(0, 7),
        $kind === 'nzint' => mt_rand(0, 1) ? mt_rand(1, 5) : -mt_rand(1, 5),
        $kind === 'b22' => 4194304 - mt_rand(0, 6),   /* (an integer input at ggml's bound: 2^22 - 6 .. 2^22) */
        $kind === 'b24' => 16777216 + 2 * mt_rand(-3, 3) + 1,   /* (odd integers next to 2^24: Float32 rounds those past it) */
        $kind === 'small' => mt_rand(0, 3) - 1.5,   /* (ties: equal values) */
        $kind === 'unit' => ($u() - 0.5) * 1.9,   /* (inside (-1, 1): asin, acos) */
        $kind === 'prob' => 0.02 + $u() * 0.96,
        str_starts_with($kind, 'idx:') => mt_rand(-(int)substr($kind, 4), (int)substr($kind, 4) - 1),
        str_starts_with($kind, 'idx+:') => mt_rand(0, (int)substr($kind, 5) - 1),
    };
    return $v;
}

/** an input: dtype, shape, kind, layout c (contiguous), t (the axes reversed in memory), s (every other element of the last axis) */
function make_input(array $spec): Tensor
{
    $dt = dt($spec['dtype']); $shape = $spec['shape']; $layout = $spec['layout'] ?? 'c';
    if (isset($spec['values'])) $vals = $spec['values'];
    $store = match ($layout) { 'c' => $shape, 't' => array_reverse($shape), 's' => [...array_slice($shape, 0, -1), 2 * end($shape)] };
    $n = (int)array_product($store);
    if (str_starts_with($spec['dtype'], 'Complex')) {   /* (widen round 15) complex: pairs (re, im) of the kind's values, contiguous */
        $vals ??= values($spec['kind'] ?? 'n', 2 * $n);
        return $n ? Buffer::fromString(pack('e*', ...$vals))->view(DType::Complex128, $shape)->convert($dt) : Buffer::fromString('')->view($dt, $shape);
    }
    $vals ??= values($spec['kind'] ?? 'n', $n);
    $buf = $n ? Buffer::fromString(pack('e*', ...$vals))->view(DType::Float64, [$n])->convert($dt)->buffer : Buffer::fromString('');
    if ($layout === 'c') return $buf->view($dt, $shape);
    if ($layout === 't') return $buf->view($dt, $shape, array_reverse(cstrides($store)));
    return $buf->view($dt, $shape, cstrides($store));
}

function host(Tensor $t): Tensor { return $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()); }

/** the values as a file of Float64 (in logical order) */
function dump(Tensor $t, string $file): array
{
    $t = host($t);
    $n = (int)array_product($t->shape->toArray());
    file_put_contents($file, $n ? $t->convert(iscomplex($t->dtype) ? DType::Complex128 : DType::Float64)->buffer->toString() : '');   /* (complex: pairs) */
    return ['dtype' => $t->dtype->name, 'shape' => $t->shape->toArray(), 'file' => basename($file)];
}

/** compute() with the inputs the graph reads */
function run(Skein\Project $p, Graph $g, array $vals): array
{
    return $p->compute($g, array_intersect_key($vals, $g->inputs));
}

/** the project of a target: prefer 'accuracy', matmul precision 'high' */
function target(string $t): Skein\Project
{
    static $p = [];
    return $p[$t] ??= new Skein\Project(prefer: 'accuracy', matmulPrecision: 'high', backend: $t === 'reference' || $t === 'pjrt' ? $t : 'ggml', options: $t === 'reference' || $t === 'pjrt' ? [] : ['device' => $t]);
}

function backends_ran(Skein\Project $p, Graph $g): array
{
    return array_values(array_unique(array_map(fn($x) => (string)$x['backend'], $p->stats($g)['plans'] ?? [])));
}

/* a case that kills the process (an abort in a backend) is recorded as a crash: the driver starts this again, which skips the cases done */
$crashed = is_file("$out/crashes.json") ? json_decode(file_get_contents("$out/crashes.json"), true) : [];
if (is_file("$out/current")) { $crashed[] = trim(file_get_contents("$out/current")); file_put_contents("$out/crashes.json", json_encode($crashed)); unlink("$out/current"); }
$cases = diffops_cases();
$index = [];
$t0 = microtime(true);
$only = getenv('DIFFOPS_CASES') ? array_map('intval', explode(',', getenv('DIFFOPS_CASES'))) : null;   /* (debugging: these cases only) */
foreach ($cases as $id => $c) {
    if ($only !== null && !in_array($id, $only, true)) continue;
    $dir = sprintf('%s/%04d', $out, $id);
    if (is_file("$dir/case.json")) { $index[] = $dir; continue; }
    @mkdir($dir);
    mt_srand(1000 + $id);
    $vals = []; $I = []; $rec = ['op' => $c['op'], 'attrs' => $c['attrs'] ?? [], 'label' => $c['label'], 'inputs' => [], 'targets' => []];
    foreach ($c['inputs'] as $name => $spec) {
        $vals[$name] = make_input($spec);
        $I[$name] = new Input($name, $vals[$name]->dtype, $spec['shape']);
        $rec['inputs'][$name] = dump($vals[$name], "$dir/in_$name.f64") + ['layout' => $spec['layout'] ?? 'c'];
    }
    try {
        $outs = diffops_build($c['op'], $I, $c['attrs'] ?? []);
        $fg = new Graph(array_combine(array_map(fn($k) => "o$k", array_keys($outs)), array_values($outs)));
        $want = run(new Skein\Project(backend: 'reference'), $fg, $vals);
    } catch (Throwable $e) {
        $rec['build_error'] = get_class($e) . ': ' . $e->getMessage();
        file_put_contents("$dir/case.json", json_encode($rec, JSON_PRETTY_PRINT));
        $index[] = $dir;
        continue;
    }
    /* the gradient: of sum_k sum(o_k * cot_k) (the float results), with respect to the float inputs */
    $gg = null;
    $wrt = array_filter($I, fn($k) => isfloat($vals[$k]->dtype), ARRAY_FILTER_USE_KEY);
    if (($c['grad'] ?? true) && $wrt) {
        $loss = null; $k = 0;
        foreach ($outs as $j => $o) {
            $w = $want[$j];
            if (!isfloat($w->dtype)) continue;
            $cn = "cot$j";
            $cdt = iscomplex($w->dtype) ? 'Complex64' : 'Float32';
            $vals[$cn] = make_input(['dtype' => $cdt, 'shape' => $w->shape->toArray(), 'kind' => 'n']);
            $rec['cotangents'][$j] = dump($vals[$cn], "$dir/cot$j.f64");
            $ci = new Input($cn, dt($cdt), $w->shape->toArray());
            /* (a complex result: the real loss re(o) re(c) + im(o) im(c), real(o conj(c))) */
            $term = iscomplex($w->dtype) ? new Sum(new Cast(new Skein\Real(new Mul($o, new Skein\Conj($ci))), DType::Float32)) : new Sum(new Mul(new Cast($o, DType::Float32), $ci));
            $loss = $loss === null ? $term : new Add($loss, $term);
        }
        if ($loss !== null) {
            try {
                $gr = Skein\grad($loss, $wrt);
                $gg = new Graph(array_combine(array_map(fn($k) => "g_$k", array_keys($gr)), array_values($gr)));
            } catch (Throwable $e) { $rec['grad_build_error'] = get_class($e) . ': ' . $e->getMessage(); }
        }
    }
    foreach ($targets as $t) {
        $r = ['fwd' => null, 'grad' => null];
        foreach (['fwd' => $fg, 'grad' => $gg] as $what => $g) {
            if ($g === null) continue;
            if (in_array("$id|$t|$what", $crashed, true)) { $r[$what] = ['status' => 'crash', 'error' => 'the process died (an abort)']; continue; }
            file_put_contents("$out/current", "$id|$t|$what");
            $tp = target($t);
            try {
                $res = run($tp, $g, $vals);
                $files = [];
                $names = array_keys($what === 'fwd' ? $outs : $wrt);
                foreach (array_values($res) as $j => $v) $files[$names[$j]] = dump($v, "$dir/{$what}_" . preg_replace('/\W/', '_', $t) . "_{$names[$j]}.f64");
                $r[$what] = ['status' => 'ok', 'outputs' => $files, 'ran_on' => backends_ran($tp, $g)];
            } catch (Throwable $e) {
                $r[$what] = ['status' => 'error', 'error' => get_class($e) . ': ' . substr($e->getMessage(), 0, 400)];
            }
        }
        $rec['targets'][$t] = $r;
        @unlink("$out/current");
    }
    file_put_contents("$dir/case.json", json_encode($rec, JSON_PRETTY_PRINT));
    $index[] = $dir;
}
file_put_contents("$out/index.json", json_encode(['targets' => $targets, 'cases' => array_map('basename', $index)]));
fprintf(STDERR, "%d cases on %s in %.1f s\n", count($cases), implode(', ', $targets), microtime(true) - $t0);
