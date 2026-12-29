<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* tools/fuzz/misuse.php: the misuse fuzzer. Wrong calls of every operation of tools/diffops/cases.php (each of its cases mutated: wrong dtypes,
 * mismatched shapes, rank 0 and ranks 7 and 9, empty and huge dimensions, NaN and infinities, indices out of range given as inputs and computed in
 * the graph, non-contiguous, offset and misaligned views, inputs on another device), of the PHP entry points (Graph, compute(), computeInto(),
 * withInputs(), Project (new Project(), add(), its settings and devices), Input, grad(), the control operations, load() / save(), Trainer::step()) and corrupt and
 * truncated files for every loader (npy, npz, safetensors and its index, gguf, onnx, a saved model directory, a Hugging Face model directory).
 * Seeded (MISUSE_SEED, default 1): the same cases and values on every run and every machine.
 *
 *   php misuse.php run <out dir> <target> <set>     the cases of the set ('fast' or 'full') on one target ('reference', 'ggml-cuda:0', 'pjrt' ...):
 *                                                   a line of <target>.jsonl per case; <target>.current names the case running (misuse.sh, the
 *                                                   driver, records a case whose process died or hung, then starts this again after it)
 *   php misuse.php report <out dir> <set>           per category and target the outcomes, and every bug: a crash, an abort, a hang, a sanitizer
 *                                                   report or a PHP fatal error; a call that must fail and returned; a result that differs from the
 *                                                   reference backend's; a call the reference refuses that a target accepts. Exit status 1 when
 *                                                   there is a bug.
 *   php misuse.php list <set>                       the cases
 * MISUSE_CASES=<id,id,...>: run only those; MISUSE_DUMP=1: an operation case's input values to stderr (to reproduce one).
 *
 * A pass is a PHP exception, or a result: the reference backend's is the truth (where a case's inputs are views, the reference computes from
 * contiguous copies of them), every other target's must equal it (exact for integers and Bool; floating point within 2e-2 relative to the
 * largest value: the GPUs' Float16 attention and products), NaN where it has NaN and the same infinities. Documented differences are not bugs:
 * on ggml integers beyond 2^24 (held in Int32 or Float32), and the order of equal values' indices in sort, argsort and topk on its GPUs (the
 * indices compared as the values they pick); inputs on another device are computed by the reference from host copies. */
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input};
use Skein\{Add, Arange, Bitcast, BroadcastTo, Cast, Concat, Cond, CrossEntropy, CustomVjp, Exp, Full, Less, MatMul, MatMulNbits, Maximum, Neg, OneHot, Pad, Permute, Philox, Quantized, RepeatInterleave, Reshape, Rope, Scan, Shard, Slice, Sub, Sum, Take, TakeAlongAxis, UpdateSlice, WhileLoop};

require (getenv('SKEIN_STD') ?: __DIR__ . '/../../bindings/php/skein-std') . '/vendor/autoload.php';
require __DIR__ . '/../diffops/cases.php';

const HUGE = [1 << 20, 1 << 21];   /* (2^41 elements: far beyond any device's memory, and any host's) */
const TOL = 2e-2;

function dt(string $n): DType { return constant(DType::class . "::$n"); }
function isfloat(DType $d): bool { return in_array($d->name, ['Float64', 'Float32', 'Float16', 'BFloat16'], true); }

function cstrides(array $shape): array
{
    $s = []; $m = 1;
    for ($k = count($shape) - 1; $k >= 0; $k--) { $s[$k] = $m; $m *= max(1, $shape[$k]); }
    ksort($s);
    return $s;
}

/** values of a kind (tools/diffops/run.php's, and 'nonfinite': NaN, infinities and ordinary values mixed) */
function values(string $kind, int $n): array
{
    $u = fn() => mt_rand() / mt_getrandmax();
    if ($kind === 'distinct') { $v = range(0, $n - 1); shuffle($v); return array_map(fn($x) => ($x - $n / 2) * 0.37, $v); }
    $v = [];
    for ($i = 0; $i < $n; $i++) $v[] = match (true) {
        $kind === 'n' => ($u() - 0.5) * 4,
        $kind === 'pos' => 0.1 + $u() * 2.9,
        $kind === 'nz' => (mt_rand(0, 1) ? 1 : -1) * (0.25 + $u() * 1.75),
        $kind === 'int' => mt_rand(-9, 9),
        $kind === 'uint' => mt_rand(0, 15),
        $kind === 'bool' => mt_rand(0, 1),
        $kind === 'shift' => mt_rand(0, 7),
        $kind === 'nzint' => mt_rand(0, 1) ? mt_rand(1, 5) : -mt_rand(1, 5),
        $kind === 'small' => mt_rand(0, 3) - 1.5,
        $kind === 'nonfinite' => [NAN, INF, -INF, 0.0, 1.5, -2.25][mt_rand(0, 5)],
        str_starts_with($kind, 'idx:') => mt_rand(-(int)substr($kind, 4), (int)substr($kind, 4) - 1),
        str_starts_with($kind, 'idx+:') => mt_rand(0, (int)substr($kind, 5) - 1),
        str_starts_with($kind, 'const:') => (float)substr($kind, 6),
    };
    return $v;
}

/** an input: layout c (contiguous), t (axes reversed in memory), s (every other element of the last axis), n (the first axis reversed: a negative
 * stride), o (one element into its buffer), m (one byte into its buffer: misaligned) */
function make_input(array $spec): Tensor
{
    $dt = dt($spec['dtype']); $shape = $spec['shape']; $layout = $spec['layout'] ?? 'c';
    $store = match ($layout) { 't' => array_reverse($shape), 's' => [...array_slice($shape, 0, -1), 2 * end($shape)], default => $shape };
    $n = (int)array_product($store);
    $vals = $spec['values'] ?? values($spec['kind'] ?? 'n', $n);
    if (str_starts_with($dt->name, 'Int') || str_starts_with($dt->name, 'UInt') || $dt === DType::Bool) $vals = array_map(fn($x) => is_nan((float)$x) || is_infinite((float)$x) ? 0 : $x, $vals);
    $raw = $n ? Buffer::fromString(pack('e*', ...$vals))->view(DType::Float64, [$n])->convert($dt)->buffer->toString() : '';
    $es = $n ? intdiv(strlen($raw), $n) : 4;
    if ($layout === 'o' || $layout === 'm') {
        $pre = $layout === 'o' ? $es : 1;
        return Buffer::fromString(str_repeat("\0", $pre) . $raw . str_repeat("\0", 8))->view($dt, $shape, null, $pre);
    }
    $buf = Buffer::fromString($raw);
    if ($layout === 'c') return $buf->view($dt, $shape);
    if ($layout === 't') return $buf->view($dt, $shape, array_reverse(cstrides($store)));
    if ($layout === 'n') {
        $st = cstrides($shape);
        if (!$shape || $shape[0] < 2) return $buf->view($dt, $shape);
        $st[0] = -$st[0];
        return $buf->view($dt, $shape, $st, ($shape[0] - 1) * -$st[0] * $es);
    }
    return $buf->view($dt, $shape, cstrides($store));
}

function host(Tensor $t): Tensor { return $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()); }

/** a contiguous copy (the reference's inputs where a case's are views) */
function contig(Tensor $t): Tensor
{
    $t = host($t);
    return $t->convert($t->dtype);
}

/** the project of a target (round 60: a project runs a graph where it says) */
function target_project(string $t): Skein\Project
{
    static $p = [];
    return $p[$t] ??= match (true) {
        $t === 'reference', $t === 'pjrt' => new Skein\Project(backend: $t),
        default => new Skein\Project(backend: 'ggml', options: ['device' => $t]),
    };
}

/** a graph on a target: compute() and computeInto() run it in the target's project */
final class OnTarget
{
    public function __construct(public readonly Skein\Project $p, public readonly Graph $g) {}
    public function compute(array $in, string ...$names): array { return $this->p->compute($this->g, $in, ...$names); }
    public function computeInto(array $outs, array $in): void { $this->p->computeInto($this->g, $outs, $in); }
    public function __get(string $k): mixed { return $this->g->$k; }
}

function on_target(Graph $g, string $t): OnTarget
{
    return new OnTarget(target_project($t), $g);
}

/** a device other than the target's, for inputs that are elsewhere (null: none) */
function other_device(string $t): ?Buffers\Device
{
    $ggml = Skein\backends()['ggml'] ?? [];
    foreach ($ggml as $d) if ($d !== $t && !str_starts_with($d, 'ggml-cpu')) return new Skein\ggml\Device($d);
    return null;
}

/** a result as data: dtype, shape, the values (Float64; NaN and infinities as strings), at most 4096 of them */
function digest($r)
{
    if ($r instanceof Tensor) {
        $h = host($r);
        $n = (int)array_product($h->shape->toArray());
        $vals = [];
        if ($n && !in_array($h->dtype->name, ['Complex32', 'Complex64', 'Complex128', 'BComplex32'], true)) {
            $f = unpack('e*', $h->convert(DType::Float64)->buffer->toString());
            $step = max(1, intdiv($n, 4096));
            for ($i = 1; $i <= $n; $i += $step) { $x = $f[$i]; $vals[] = is_nan($x) ? 'nan' : (is_infinite($x) ? ($x > 0 ? 'inf' : '-inf') : $x); }
        }
        return ['dtype' => $h->dtype->name, 'shape' => $h->shape->toArray(), 'n' => $n, 'v' => $vals];
    }
    if (is_array($r)) return array_map('digest', $r);
    if (is_float($r) && (is_nan($r) || is_infinite($r))) return (string)$r;
    if (is_object($r)) return ['object' => get_class($r)];
    return $r;
}

/** an operation's case of diffops_cases() run with these input specs ($wrap: per input name, what to make of the Input in the graph) */
function op_run(array $c, array $inputs, string $t, int $seed, array $wrap = [], bool $views = false, bool $elsewhere = false)
{
    mt_srand($seed);
    $vals = []; $I = [];
    foreach ($inputs as $name => $spec) {
        $vals[$name] = make_input($spec);
        $in = new Input($name, $vals[$name]->dtype, $spec['shape']);
        $I[$name] = isset($wrap[$name]) ? $wrap[$name]($in) : $in;
    }
    if ($views && $t === 'reference') $vals = array_map('contig', $vals);
    if ($elsewhere && $t !== 'reference') {   /* (the reference computes on host memory only: its result the oracle of the others') */
        $d = other_device($t);
        if ($d === null) return ['skip' => 'no other device'];
        $vals = array_map(fn($v) => $v->to($d), $vals);
    }
    if (getenv("MISUSE_DUMP")) foreach ($vals as $k => $v) { $f = []; $q = host($v)->toArray(); array_walk_recursive($q, function ($x) use (&$f) { $f[] = is_float($x) && !is_finite($x) ? (is_nan($x) ? "nan" : ($x > 0 ? "inf" : "-inf")) : $x; }); fwrite(STDERR, "$k: " . json_encode($f) . "\n"); }
    $outs = diffops_build($c['op'], $I, $c['attrs'] ?? []);
    $g = on_target(new Graph(array_values($outs)), $t);
    $r = $g->compute(array_intersect_key($vals, $g->inputs));
    /* sort, argsort, topk: the order of equal values' indices is ggml's on its GPUs (README-PHP): the indices compared as the values of x they
     * pick (on the reference) */
    if (in_array($c['op'], ['sort', 'argsort', 'topk'], true) && isset($vals['x']) && $r && ($ix = end($r)) instanceof Tensor && $ix->ndim === $vals['x']->ndim) {
        $x = contig($vals['x']);
        try {
            $r[array_key_last($r)] = target_project('reference')->compute(new Graph([new TakeAlongAxis(new Input('x', $x->dtype, $x->shape->toArray()), new Input('i', $ix->dtype, $ix->shape->toArray()), $c['attrs']['axis'] ?? -1)]),
                ['x' => $x, 'i' => contig($ix)])[0];
        } catch (Throwable $e) { if (getenv("MISUSE_DUMP")) fwrite(STDERR, "gather: " . $e->getMessage() . "\n"); }
    }
    return $r;
}

function kind_of(string $dtype, string $was): string
{
    if (str_starts_with($was, 'idx')) return $was;
    return match (true) { $dtype === 'Bool' => 'bool', str_starts_with($dtype, 'UInt') => 'uint', str_starts_with($dtype, 'Int') => 'int', default => 'n' };
}

/** the cases of a set: ['cat', 'label', 'expect' (throw: must fail; value: a result equal to the reference's, or an exception; any: no crash), 'run' => fn(target)] */
function misuse_cases(string $set): array
{
    $seed = (int)(getenv('MISUSE_SEED') ?: 1);
    mt_srand($seed);
    $full = $set === 'full';
    $cases = [];
    $add = function (string $cat, string $label, string $expect, Closure $run) use (&$cases) { $cases[] = compact('cat', 'label', 'expect', 'run'); };

    /* ---- the operations, mutated ---- */
    $base = diffops_cases();
    $seen = [];
    $dtypes = ['Bool', 'Int8', 'UInt8', 'Int32', 'Int64', 'Float16', 'BFloat16', 'Float32', 'Float64', 'Complex64'];
    foreach ($base as $id => $c) {
        $first = !isset($seen[$c['op']]);
        $seen[$c['op']] = true;
        if (!$full && !$first) continue;   /* (fast: one case per operation) */
        $ins = $c['inputs'];
        $names = array_keys($ins);
        $L = $c['label'];
        $s0 = 7919 * $id + $seed;
        if ($names) {
            /* wrong dtypes: one input at a time (two dtypes each in the full set) */
            foreach ($names as $j => $nm) foreach (array_slice(array_values(array_filter($dtypes, fn($d) => $d !== $ins[$nm]['dtype'])), ($id + $j) % 7, $full ? 2 : 1) as $d) {
                $m = $ins; $m[$nm]['dtype'] = $d; $m[$nm]['kind'] = kind_of($d, $ins[$nm]['kind'] ?? 'n');
                if (!($c['op'] === 'set_rows' && $nm === 'i')) unset($m[$nm]['values']);   /* (set_rows(): its distinct indices kept; a repeated one writes one of its rows, which is not specified) */
                $add('dtype', "$L | $nm as $d", 'value', fn($t) => op_run($c, $m, $t, $s0));
            }
            /* mismatched shapes: one input's shape changed (an axis longer, one dropped, one added) */
            foreach ($names as $j => $nm) foreach ($full ? ['longer', 'dropped', 'added'] : [['longer', 'dropped', 'added'][($id + $j) % 3]] as $how) {
                $m = $ins; $sh = $m[$nm]['shape'];
                if ($how === 'longer') { if (!$sh) $sh = [2]; else $sh[($id + $j) % count($sh)] += 1; }
                elseif ($how === 'dropped') { if (!$sh) continue; array_pop($sh); }
                else $sh[] = 3;
                $m[$nm]['shape'] = $sh; unset($m[$nm]['values']);
                $add('shape', "$L | $nm $how: [" . implode(',', $sh) . ']', 'value', fn($t) => op_run($c, $m, $t, $s0));
            }
            /* rank 0: every input a scalar */
            $m = array_map(fn($s) => ['shape' => []] + array_diff_key($s, ['values' => 1]) , $ins);
            $add('rank', "$L | every input rank 0", 'value', fn($t) => op_run($c, $m, $t, $s0));
            /* ranks 7 and 9: every input with axes of 1 and 2 in front */
            foreach ($full ? [7, 9] : [7] as $r) {
                $m = array_map(function ($s) use ($r) { $pre = array_fill(0, max(1, $r - count($s['shape'])), 1); $pre[0] = 2; return ['shape' => [...$pre, ...$s['shape']]] + array_diff_key($s, ['values' => 1]); }, $ins);
                $add('rank', "$L | every input rank $r or more", 'value', fn($t) => op_run($c, $m, $t, $s0));
            }
            /* empty: one axis of one input 0 */
            $nm = $names[$id % count($names)];
            $m = $ins; $sh = $m[$nm]['shape'] ?: [1]; $sh[$id % count($sh)] = 0; $m[$nm]['shape'] = $sh; unset($m[$nm]['values']);
            $add('empty', "$L | $nm [" . implode(',', $sh) . ']', 'value', fn($t) => op_run($c, $m, $t, $s0));
            /* huge: one input broadcast in the graph to 2^41 times its size */
            $nm = $names[($id + 1) % count($names)];
            $hw = [$nm => fn($in) => new BroadcastTo($in, [...HUGE, ...$ins[$nm]['shape']])];
            $add('huge', "$L | $nm broadcast to [" . implode(',', HUGE) . ', ...]', 'throw', fn($t) => op_run($c, $ins, $t, $s0, $hw));
            /* NaN and infinities in every floating-point input */
            $fl = array_filter($ins, fn($s) => in_array($s['dtype'], ['Float32', 'Float16', 'BFloat16', 'Float64'], true));
            if ($fl) {
                $m = $ins;
                foreach ($fl as $k => $s) { $m[$k]['kind'] = 'nonfinite'; unset($m[$k]['values']); }
                $add('nonfinite', "$L | NaN and infinities", 'value', fn($t) => op_run($c, $m, $t, $s0));
            }
            /* views: non-contiguous, a negative stride, offset and misaligned (the reference reads contiguous copies) */
            foreach ($full ? ['t', 's', 'n', 'o', 'm'] : [['t', 's', 'n', 'o', 'm'][$id % 5]] as $lay) {
                $m = array_map(fn($s) => ['layout' => $lay] + $s, $ins);
                if ($lay === 's' || $lay === 't') foreach ($m as &$s) if (!$s['shape']) $s['layout'] = 'c';
                unset($s);
                $add('view', "$L | every input layout $lay", 'value', fn($t) => op_run($c, $m, $t, $s0, [], true));
            }
            /* inputs on another device than the target's */
            $add('device', "$L | inputs on another device", 'value', fn($t) => op_run($c, $ins, $t, $s0, [], false, true));
        }
        /* indices out of range: as inputs and computed in the graph (maximum(i, -2^40)); -1 (in range: from the end) */
        foreach ($ins as $nm => $s) {
            if (!str_starts_with($s['kind'] ?? '', 'idx') && !($c['op'] === 'set_rows' && $nm === 'i')) continue;
            if ($c['op'] === 'rope') continue;   /* (positions, not indices: any integer) */
            $n = (int)preg_replace('/^idx\+?:/', '', $s['kind'] ?? 'idx:6');
            if ($c['op'] === 'set_rows') $n = $ins['x']['shape'][0];
            $bad = $full ? [$n, $n + 5, -$n - 1, 1 << 31, 1 << 40, PHP_INT_MIN] : [$n, -$n - 1, 1 << 40];
            foreach ($bad as $v) foreach (['input', 'computed'] as $how) {
                $m = $ins; $m[$nm]['kind'] = "const:$v"; unset($m[$nm]['values']);
                if (!$m[$nm]['shape'] && $how === 'computed') continue;
                if ($s['dtype'] === 'Int32' && ($v >= 1 << 31 || $v < -(1 << 31))) continue;   /* (not an Int32: it would be cut to one) */
                $w = $how === 'computed' ? [$nm => fn($in) => new Maximum($in, $v === PHP_INT_MIN ? PHP_INT_MIN : -(1 << 40))] : [];
                /* (set_rows(): indices in range are a precondition (the reference's decomposition writes none for the others); one_hot(): zeros) */
                /* (cross_entropy(): a NaN loss there on a backend that runs its decomposition, an error after the run on ggml) */
                $exp = in_array($c['op'], ['set_rows', 'one_hot', 'cross_entropy'], true) || in_array(0, $s['shape'], true) ? 'value' : 'throw';   /* (no indices: nothing out of range) */
                $add('index', "$L | $nm all $v ($how)", $exp, fn($t) => op_run($c, $m, $t, $s0, $w));
            }
            $m = $ins; $m[$nm]['kind'] = 'const:-1'; unset($m[$nm]['values']);
            /* (set_rows(): every row to the last: a repeated index, one of its rows, which one is not specified) */
            $add('index', "$L | $nm all -1 (from the end)", $c['op'] === 'set_rows' && array_product($s['shape']) > 1 ? 'any' : 'value', fn($t) => op_run($c, $m, $t, $s0));
        }
    }

    /* ---- the entry points ---- */
    $x23 = fn() => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
    $X = fn() => new Input('x', DType::Float32, [2, 3]);
    $G = fn($outs, $t) => on_target(new Graph($outs), $t);
    $api = [
        /* Graph */
        ['graph', 'new Graph([]) computed', 'any', fn($t) => $G([], $t)->compute([])],
        ['graph', 'new Graph([5, 2.5, true]) (PHP scalars)', 'value', fn($t) => $G([5, 2.5, true], $t)->compute([])],
        ['graph', 'new Graph([new stdClass])', 'throw', fn($t) => $G([new stdClass], $t)->compute([])],
        ['graph', 'new Graph([[1, 2]]) (a nested array)', 'throw', fn($t) => $G([[1, 2]], $t)->compute([])],
        ['graph', 'new Graph(["s" => "text"])', 'throw', fn($t) => $G(['s' => 'text'], $t)->compute([])],
        ['graph', 'an Input as the output', 'value', fn($t) => $G([$X()], $t)->compute(['x' => $x23()])],
        ['graph', 'inputs listing a non-Input', 'throw', fn($t) => on_target(new Graph([new Exp($X())], [new Exp($X())]), $t)->compute(['x' => $x23()])],
        ['graph', 'two Inputs named x of different dtypes', 'throw', fn($t) => $G([new Add($X(), new Input('x', DType::Int32, [2, 3]))], $t)->compute(['x' => $x23()])],
        ['graph', 'two Inputs named x of different shapes', 'throw', fn($t) => $G([new Add($X(), new Input('x', DType::Float32, [3]))], $t)->compute(['x' => $x23()])],
        /* compute() */
        ['compute', 'an input missing', 'throw', fn($t) => $G([new Exp($X())], $t)->compute([])],
        ['compute', 'an input of another name', 'throw', fn($t) => $G([new Exp($X())], $t)->compute(['y' => $x23()])],
        ['compute', 'an input and one more of another name', 'value', fn($t) => $G([new Exp($X())], $t)->compute(['x' => $x23(), 'y' => $x23()])],
        ['compute', 'an input of the wrong dtype (Int32 for Float32)', 'value', fn($t) => $G([new Exp($X())], $t)->compute(['x' => Buffer::fromString(pack('l*', 1, 2, 3, 4, 5, 6))->view(DType::Int32, [2, 3])])],
        ['compute', 'an input of the wrong shape', 'throw', fn($t) => $G([new Exp($X())], $t)->compute(['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])])],
        ['compute', 'an input of the wrong rank 7', 'throw', fn($t) => $G([new Exp($X())], $t)->compute(['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [1, 1, 1, 1, 1, 2, 3])])],
        ['compute', 'a PHP int for a tensor input', 'value', fn($t) => $G([new Exp(new Input('x', DType::Float32, []))], $t)->compute(['x' => 3])],
        ['compute', 'a string for an input', 'throw', fn($t) => $G([new Exp($X())], $t)->compute(['x' => 'abc'])],
        ['compute', 'null for an input', 'throw', fn($t) => $G([new Exp($X())], $t)->compute(['x' => null])],
        ['compute', 'a PHP array for an input', 'value', fn($t) => $G([new Exp($X())], $t)->compute(['x' => [[1, 2, 3], [4, 5, 6]]])],
        ['compute', 'an input of unknown shape bound to rank 7', 'value', fn($t) => $G([new Exp(new Input('x', DType::Float32))], $t)->compute(['x' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [1, 1, 1, 1, 1, 1, 2])])],
        ['compute', 'one tensor bound to two inputs', 'value', fn($t) => $G([new Sub($X(), new Input('y', DType::Float32, [2, 3]))], $t)->compute(['x' => ($v = $x23()), 'y' => $v])],
        ['compute', 'an input filled twice (withInputs, then compute())', 'value', fn($t) => $G([new Exp($X())], $t)->withInputs(['x' => $x23()])->compute(['x' => Buffer::fromString(pack('g*', 0, 0, 0, 0, 0, 0))->view(DType::Float32, [2, 3])])],
        ['compute', 'withInputs twice for one input', 'value', fn($t) => $G([new Exp($X())], $t)->withInputs(['x' => $x23()])->withInputs(['x' => Buffer::fromString(pack('g*', 0, 0, 0, 0, 0, 0))->view(DType::Float32, [2, 3])])->compute([])],
        ['compute', 'withInputs of an unknown name', 'throw', fn($t) => $G([new Exp($X())], $t)->withInputs(['nope' => $x23()])->compute(['x' => $x23()])],
        ['compute', 'withInputs of a string', 'throw', fn($t) => $G([new Exp($X())], $t)->withInputs(['x' => 'abc'])->compute([])],
        ['compute', 'compute() with a names argument that is not an output', 'throw', fn($t) => $G(['a' => new Exp($X())], $t)->compute(['x' => $x23()], 'nope')],
        ['compute', 'a NaN scalar input of an Int64 Input', 'throw', fn($t) => $G([new Neg(new Input('i', DType::Int64, []))], $t)->compute(['i' => NAN])],
        ['compute', 'an Int64 input with values beyond 2^53 (exact)', 'value', fn($t) => $G([new Add(new Input('i', DType::Int64, [2]), 1)], $t)->compute(['i' => Buffer::fromString(pack('q*', (1 << 62) + 1, PHP_INT_MAX - 1))->view(DType::Int64, [2])])],
        /* computeInto() */
        ['computeInto', 'a destination of the wrong shape', 'throw', fn($t) => $G([new Exp($X())], $t)->computeInto([($d = Buffer::fromString(str_repeat("\0", 16))->view(DType::Float32, [4]))], ['x' => $x23()])],
        ['computeInto', 'a destination of the wrong dtype', 'throw', fn($t) => $G([new Exp($X())], $t)->computeInto([Buffer::fromString(str_repeat("\0", 48))->view(DType::Float64, [2, 3])], ['x' => $x23()])],
        ['computeInto', 'a read-only destination', 'throw', fn($t) => $G([new Exp($X())], $t)->computeInto([Buffer::fromString(str_repeat("\0", 24), false)->view(DType::Float32, [2, 3])], ['x' => $x23()])],
        ['computeInto', 'a strided destination (written through its strides)', 'value', function ($t) use ($G, $X, $x23) { $b = Buffer::fromString(str_repeat("\0", 48)); $d = $b->view(DType::Float32, [2, 3], [6, 2]); $G([new Exp($X())], $t)->computeInto([$d], ['x' => $x23()]); return [$b->view(DType::Float32, [12])]; }],
        ['computeInto', 'a misaligned destination', 'value', function ($t) use ($G, $X, $x23) { $b = Buffer::fromString(str_repeat("\0", 32)); $d = $b->view(DType::Float32, [2, 3], null, 1); $G([new Exp($X())], $t)->computeInto([$d], ['x' => $x23()]); return [$d]; }],
        ['computeInto', 'the destination is the input (in place)', 'value', function ($t) use ($G, $X, $x23) { $x = $x23(); $G([new Exp($X())], $t)->computeInto([$x], ['x' => $x]); return [$x]; }],
        ['computeInto', 'fewer destinations than outputs', 'throw', fn($t) => $G([new Exp($X()), new Neg($X())], $t)->computeInto([Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [2, 3])], ['x' => $x23()])],
        ['computeInto', 'more destinations than outputs', 'throw', fn($t) => $G([new Exp($X())], $t)->computeInto([Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [2, 3]), Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [2, 3])], ['x' => $x23()])],
        ['computeInto', 'a destination that is not a tensor', 'throw', fn($t) => $G([new Exp($X())], $t)->computeInto([42], ['x' => $x23()])],
        ['computeInto', 'a destination on another device', 'value', function ($t) use ($G, $X, $x23) { $o = other_device($t); if (!$o) return ['skip' => 'no other device']; $d = Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [2, 3])->to($o); $G([new Exp($X())], $t)->computeInto([$d], ['x' => $x23()]); return [$d]; }],
        ['computeInto', 'Expression::computeInto() of the wrong shape', 'throw', fn($t) => (new Exp($X()))->computeInto(Buffer::fromString(str_repeat("\0", 16))->view(DType::Float32, [4]), ['x' => $x23()])],
        /* where and how a project runs a recipe: new Project(), add() */
        ['backend', "new Project(backend: 'nope')", 'throw', fn($t) => (new Skein\Project(backend: 'nope'))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "Project(backend: 'ggml', device: 'ggml-nope:7')", 'throw', fn($t) => (new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-nope:7']))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "Project(backend: 'ggml', device: [])", 'throw', fn($t) => (new Skein\Project(backend: 'ggml', options: ['device' => []]))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "Project(backend: 'auto', devices: [])", 'any', fn($t) => (new Skein\Project(backend: 'auto', options: ['devices' => []]))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "Project(backend: 'auto', devices: ['nope:0'])", 'throw', fn($t) => (new Skein\Project(backend: 'auto', options: ['devices' => ['nope:0']]))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "add(recipe, prefer: 'banana')", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), prefer: 'banana')],
        ['backend', "add(recipe, matmulPrecision: '5')", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), matmulPrecision: '5')],
        ['backend', "add(recipe, maxBatch: -1)", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), maxBatch: -1)],
        ['backend', "add(recipe, stages: ['0' => ['nope' => 1]])", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), stages: ['0' => ['nope' => 1]])],
        ['backend', "add(recipe, stages: 5)", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), stages: 5)],
        ['backend', "add(recipe, devices: [5])", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), devices: [5])],
        ['backend', "add(recipe, devices: 'nope:9'), run", 'throw', function ($t) use ($X, $x23) { $p = new Skein\Project(); $g = new Graph([new Exp($X())]); $p->add($g, devices: 'nope:9'); return $p->compute($g, ['x' => $x23()]); }],
        ['backend', "add(recipe, runsPerRound: 2) without a name", 'throw', fn($t) => target_project($t)->add(new Graph([new Exp($X())]), runsPerRound: 2.0)],
        ['backend', "add(new stdClass)", 'throw', fn($t) => target_project($t)->add(new stdClass)],
        ['backend', "compute(an Expression, names)", 'throw', fn($t) => target_project($t)->compute(new Exp($X()), ['x' => $x23()], 'y')],
        ['backend', "computeInto(an Expression, an array)", 'throw', fn($t) => target_project($t)->computeInto(new Exp($X()), [], ['x' => $x23()])],
        ['backend', "computeInto(a Graph, a Tensor)", 'throw', fn($t) => target_project($t)->computeInto(new Graph([new Exp($X())]), $x23(), ['x' => $x23()])],
        ['backend', "new Project(prefer: 'x')", 'throw', fn($t) => new Skein\Project(prefer: 'x')],
        ['backend', "new Project(maxBatch: -3)", 'throw', fn($t) => new Skein\Project(maxBatch: -3)],
        ['backend', "new Project(options: [NAN])", 'any', fn($t) => (new Skein\Project(options: ['x' => NAN]))->compute(new Graph([new Exp($X())]), ['x' => $x23()])],
        ['backend', "Project::default()->setBudget()", 'throw', fn($t) => Skein\Project::default()->setBudget('cpu', '1G')],
        ['backend', "Project::default()->setHoldWindow()", 'throw', fn($t) => Skein\Project::default()->setHoldWindow(1.0)],
        ['backend', "eager('nope')", 'throw', fn($t) => Skein\eager('nope')],
        ['backend', 'withDimensions() with a negative bound', 'throw', fn($t) => $G([new Exp(new Input('x', DType::Float32, [null]))], $t)->withDimensions(['x' => [-5]])],
        /* Input and Expression */
        ['input', "new Input('')", 'throw', fn($t) => $G([new Exp(new Input('', DType::Float32, [2]))], $t)->compute(['' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [2])])],
        ['input', 'an Input of shape [-1]', 'throw', fn($t) => new Input('x', DType::Float32, [-1])],
        ['input', 'an Input of shape [2^62]', 'throw', fn($t) => $G([new Exp(new Input('x', DType::Float32, [1 << 62]))], $t)->compute(['x' => $x23()])],
        ['input', 'an Input of shape [2^40, 2^40] (the element count overflows)', 'throw', fn($t) => $G([new Exp(new Input('x', DType::Float32, [1 << 40, 1 << 40]))], $t)->compute(['x' => $x23()])],
        ['input', 'an Input of shape ["a"] (a named dimension)', 'value', fn($t) => $G([new Exp(new Input('x', DType::Float32, ['a', 3]))], $t)->compute(['x' => $x23()])],
        ['input', 'an Input of rank 40', 'throw', fn($t) => $G([new Exp(new Input('x', DType::Float32, array_fill(0, 40, 1)))], $t)->compute(['x' => Buffer::fromString(pack('g', 1))->view(DType::Float32, array_fill(0, 40, 1))])],
        ['input', "an Expression's ['nope']", 'throw', fn($t) => (new Exp($X()))['nope']],
        ['input', "an Expression's [100] (an index past its axis)", 'throw', fn($t) => $G([(new Exp($X()))[100]], $t)->compute(['x' => $x23()])],
        ['input', "an Expression's [-3] (an index before its axis)", 'throw', fn($t) => $G([(new Exp($X()))[-3]], $t)->compute(['x' => $x23()])],
        ['input', 'an Expression assigned to ($e[0] = 1)', 'throw', function ($t) use ($X) { $e = new Exp($X()); $e[0] = 1; return $e; }],
        /* creation and shapes */
        ['huge', 'full([2^40, 2^20])', 'throw', fn($t) => $G([new Full([1 << 40, 1 << 20], 1.0, DType::Float32)], $t)->compute([])],
        ['huge', 'full([2^62, 4]) (bytes overflow)', 'throw', fn($t) => $G([new Full([1 << 62, 4], 1.0, DType::Float32)], $t)->compute([])],
        ['huge', 'full([-3])', 'throw', fn($t) => $G([new Full([-3], 1.0, DType::Float32)], $t)->compute([])],
        ['huge', 'arange(0, 2^45)', 'throw', fn($t) => $G([new Arange(0, 1 << 45, 1, DType::Int64)], $t)->compute([])],
        ['huge', 'arange(0, 10, 0) (a step of 0)', 'throw', fn($t) => $G([new Arange(0, 10, 0, DType::Int64)], $t)->compute([])],
        ['huge', 'arange(0, NAN, 1)', 'throw', fn($t) => $G([new Arange(0.0, NAN, 1.0, DType::Float32)], $t)->compute([])],
        ['huge', 'arange(0, INF, 1)', 'throw', fn($t) => $G([new Arange(0.0, INF, 1.0, DType::Float32)], $t)->compute([])],
        ['huge', 'reshape(x, [2^40, -1])', 'throw', fn($t) => $G([new Reshape($X(), [1 << 40, -1])], $t)->compute(['x' => $x23()])],
        ['huge', 'reshape(x, [-1, -1])', 'throw', fn($t) => $G([new Reshape($X(), [-1, -1])], $t)->compute(['x' => $x23()])],
        ['huge', 'reshape(x, [-2, 3])', 'throw', fn($t) => $G([new Reshape($X(), [-2, -3])], $t)->compute(['x' => $x23()])],
        ['huge', 'pad(x, [[0, 2^40], [0, 0]])', 'throw', fn($t) => $G([new Pad($X(), [[0, 1 << 40], [0, 0]])], $t)->compute(['x' => $x23()])],
        ['huge', 'repeat_interleave(x, 2^40)', 'throw', fn($t) => $G([new RepeatInterleave($X(), 1 << 40, 0)], $t)->compute(['x' => $x23()])],
        ['huge', 'one_hot(i, 2^40)', 'throw', fn($t) => $G([new OneHot(new Input('i', DType::Int64, [2]), 1 << 40, DType::Float32)], $t)->compute(['i' => Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2])])],
        ['huge', 'topk(x, 2^40)', 'throw', fn($t) => $G((fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 1 << 40)))($X()), $t)->compute(['x' => $x23()])],
        ['huge', 'topk(x, -1)', 'throw', fn($t) => $G((fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, -1)))($X()), $t)->compute(['x' => $x23()])],
        ['huge', 'topk(x, 4) of an axis of 3', 'throw', fn($t) => $G((fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 4)))($X()), $t)->compute(['x' => $x23()])],
        ['huge', 'philox(1, 0, [2^40, 2^10])', 'throw', fn($t) => $G([new Philox(1, 0, [1 << 40, 1 << 10])], $t)->compute([])],
        ['huge', 'philox(1, 0, [-1])', 'throw', fn($t) => $G([new Philox(1, 0, [-1])], $t)->compute([])],
        ['huge', 'matmul [1, 2^20] x [2^20, 2^21] of broadcast values', 'throw', fn($t) => $G([new MatMul(new Full([1, 1 << 20], 1.0, DType::Float32), new Full([1 << 20, 1 << 21], 1.0, DType::Float32))], $t)->compute([])],
        ['huge', 'a 2^41-element sum', 'any', fn($t) => $G([new Sum(new BroadcastTo($X(), [...HUGE, 2, 3]))], $t)->compute(['x' => $x23()])],
        /* movement and indexing arguments */
        ['shape', 'concat([])', 'throw', fn($t) => new Concat([])],
        ['shape', 'concat([x, "a"])', 'throw', fn($t) => new Concat([$X(), 'a'])],
        ['shape', 'concat along axis 5 of rank 2', 'throw', fn($t) => $G([new Concat([$X(), $X()], 5)], $t)->compute(['x' => $x23()])],
        ['shape', 'take along axis 9', 'throw', fn($t) => $G([new Take($X(), 0, 9)], $t)->compute(['x' => $x23()])],
        ['shape', 'take with Float32 indices', 'throw', fn($t) => $G([new Take($X(), new Input('i', DType::Float32, [1]), 0)], $t)->compute(['x' => $x23(), 'i' => Buffer::fromString(pack('g', 1))->view(DType::Float32, [1])])],
        ['shape', 'permute(x, [0, 0])', 'throw', fn($t) => $G([new Permute($X(), [0, 0])], $t)->compute(['x' => $x23()])],
        ['shape', 'permute(x, [0, 5])', 'throw', fn($t) => $G([new Permute($X(), [0, 5])], $t)->compute(['x' => $x23()])],
        ['shape', 'slice(x, [[0, 1, 0]]) (a step of 0)', 'throw', fn($t) => $G([new Slice($X(), [[0, 1, 0]])], $t)->compute(['x' => $x23()])],
        ['shape', 'slice(x, [[PHP_INT_MIN, PHP_INT_MAX, PHP_INT_MIN]])', 'value', fn($t) => $G([new Slice($X(), [[PHP_INT_MIN, PHP_INT_MAX, PHP_INT_MIN]])], $t)->compute(['x' => $x23()])],
        ['shape', 'slice(x, three ranges of rank 2)', 'throw', fn($t) => $G([new Slice($X(), [[0, 1], [0, 1], [0, 1]])], $t)->compute(['x' => $x23()])],
        ['shape', 'update_slice(x, values larger than x)', 'throw', fn($t) => $G([new UpdateSlice($X(), new Full([3, 3], 1.0, DType::Float32), [0, 0])], $t)->compute(['x' => $x23()])],
        ['shape', 'update_slice(x, v, [5, 0]) (outside)', 'throw', fn($t) => $G([new UpdateSlice($X(), new Full([1, 3], 1.0, DType::Float32), [5, 0])], $t)->compute(['x' => $x23()])],
        ['shape', 'update_slice(x, v, [-1, 0])', 'throw', fn($t) => $G([new UpdateSlice($X(), new Full([1, 3], 1.0, DType::Float32), [-1, 0])], $t)->compute(['x' => $x23()])],
        ['index', 'update_slice() at a start computed in the graph out of range (5)', 'throw', fn($t) => $G([new UpdateSlice($X(), new Full([1, 3], 1.0, DType::Float32), [new Add(new Input('s', DType::Int64, []), 3), 0])], $t)->compute(['x' => $x23(), 's' => Buffer::fromString(pack('q', 2))->view(DType::Int64, [])])],
        ['index', 'update_slice() at a start computed in the graph, -1', 'throw', fn($t) => $G([new UpdateSlice($X(), new Full([1, 3], 1.0, DType::Float32), [new Sub(new Input('s', DType::Int64, []), 3), 0])], $t)->compute(['x' => $x23(), 's' => Buffer::fromString(pack('q', 2))->view(DType::Int64, [])])],
        ['index', 'update_slice() at a start computed in the graph, in range', 'value', fn($t) => $G([new UpdateSlice($X(), new Full([1, 3], 1.0, DType::Float32), [new Sub(new Input('s', DType::Int64, []), 1), 0])], $t)->compute(['x' => $x23(), 's' => Buffer::fromString(pack('q', 2))->view(DType::Int64, [])])],
        ['index', 'take() of an axis of 1 at index 3 (computed)', 'throw', fn($t) => $G([new Take(new Input('x', DType::Float32, [1, 3]), new Add(new Input('i', DType::Int64, [1]), 3), 0)], $t)->compute(['x' => Buffer::fromString(pack('g*', 1, 2, 3))->view(DType::Float32, [1, 3]), 'i' => Buffer::fromString(pack('q', 0))->view(DType::Int64, [1])])],
        ['index', 'take() of an axis of 1 at index 3 (an input)', 'throw', fn($t) => $G([new Take(new Input('x', DType::Float32, [1, 3]), new Input('i', DType::Int64, [1]), 0)], $t)->compute(['x' => Buffer::fromString(pack('g*', 1, 2, 3))->view(DType::Float32, [1, 3]), 'i' => Buffer::fromString(pack('q', 3))->view(DType::Int64, [1])])],
        ['index', 'take() of one row of an input at index 9 (an input)', 'throw', fn($t) => $G([new Take($X(), new Input('i', DType::Int64, [1]), 0)], $t)->compute(['x' => $x23(), 'i' => Buffer::fromString(pack('q', 9))->view(DType::Int64, [1])])],
        ['index', 'take() at indices that are an input on another device, out of range', 'throw', function ($t) use ($G, $X, $x23) { $o = other_device($t); if (!$o) return ['skip' => 'no other device']; return $G([new Take($X(), new Input('i', DType::Int64, [2]), 0)], $t)->compute(['x' => $x23(), 'i' => Buffer::fromString(pack('q*', 0, 7))->view(DType::Int64, [2])->to($o)]); }],
        ['index', 'cross_entropy() with targets out of range (computed)', 'value', fn($t) => $G([new CrossEntropy($X(), new Add(new Input('y', DType::Int64, [2]), 5))], $t)->compute(['x' => $x23(), 'y' => Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2])])],
        ['index', 'rope() at positions 2^40', 'value', fn($t) => $G([new Rope(new Full([1, 1, 2, 4], 1.0, DType::Float32), new Input('p', DType::Int64, [2]), 10000.0)], $t)->compute(['p' => Buffer::fromString(pack('q*', 1 << 40, -5))->view(DType::Int64, [2])])],
        /* grad() and the control operations */
        ['grad', 'grad() of an integer value', 'throw', fn($t) => Skein\grad(new Sum(new Input('i', DType::Int64, [2])), [new Input('i', DType::Int64, [2])])],
        ['grad', 'grad() with respect to a string', 'throw', fn($t) => Skein\grad(new Sum($X()), ['a' => 'x'])],
        ['grad', 'grad() of a non-scalar with no seed', 'value', fn($t) => $G(Skein\grad(new Exp($X()), ['x' => $X()]), $t)->compute(['x' => $x23()])],
        ['grad', 'grad() with a seed of the wrong shape', 'throw', fn($t) => $G(Skein\grad(new Exp($X()), ['x' => $X()], new Full([5], 1.0, DType::Float32)), $t)->compute(['x' => $x23()])],
        ['grad', 'grad() with respect to a value y does not depend on', 'value', fn($t) => $G(Skein\grad(new Sum($X()), ['y' => new Input('y', DType::Float32, [2])]), $t)->compute(['x' => $x23(), 'y' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [2])])],
        ['control', 'Scan of length -1', 'throw', fn($t) => new Scan(fn($c) => [['c' => $c['c'] + 1], []], ['c' => new Full([], 0.0, DType::Float32)], -1)],
        ['control', 'Scan whose body drops a carry', 'throw', fn($t) => new Scan(fn($c) => [[], []], ['c' => new Full([], 0.0, DType::Float32)], 3)],
        ['control', 'Scan with rows shorter than its length', 'throw', fn($t) => $G([new Scan(fn($c, $row) => [['c' => $c['c'] + $row(new Full([2], 1.0, DType::Float32))], []], ['c' => new Full([], 0.0, DType::Float32)], 5)], $t)->compute([])],
        ['control', 'WhileLoop with maxIterations -2', 'throw', fn($t) => $G([new WhileLoop(fn($c) => new Less($c['c'], 5), fn($c) => ['c' => $c['c'] + 1], ['c' => new Full([], 0.0, DType::Float32)], -2)], $t)->compute([])],
        ['control', 'WhileLoop that stops only at maxIterations (10^4)', 'any', fn($t) => $G([new WhileLoop(fn($c) => new Less($c['c'], 5), fn($c) => ['c' => $c['c'] + 0], ['c' => new Full([], 0.0, DType::Float32)], 10000)], $t)->compute([])],
        ['control', 'WhileLoop with a Float32 condition', 'throw', fn($t) => $G([new WhileLoop(fn($c) => $c['c'] + 1, fn($c) => ['c' => $c['c'] + 1], ['c' => new Full([], 0.0, DType::Float32)], 4)], $t)->compute([])],
        ['control', 'Cond with branches of different shapes', 'throw', fn($t) => $G([new Cond(new Less(new Input('a', DType::Float32, []), 0), fn() => new Full([2], 1.0, DType::Float32), fn() => new Full([3], 1.0, DType::Float32))], $t)->compute(['a' => Buffer::fromString(pack('g', 1))->view(DType::Float32, [])])],
        ['control', 'Cond with a predicate of shape [2]', 'throw', fn($t) => $G([new Cond(new Less(new Input('a', DType::Float32, [2]), 0), fn() => new Full([2], 1.0, DType::Float32), fn() => new Full([2], 0.0, DType::Float32))], $t)->compute(['a' => Buffer::fromString(pack('g*', 1, -1))->view(DType::Float32, [2])])],
        ['control', 'CustomVjp of nothing', 'throw', fn($t) => new CustomVjp(fn($a) => [], fn() => [], [])],
        ['control', 'CustomVjp whose gradient has another shape than its argument', 'throw', fn($t) => Skein\grad(new Sum(new CustomVjp(fn($a) => new Exp($a['x']), fn($a, $o, $ct) => ['x' => new Sum($ct)], ['x' => $x = $X()])), ['x' => $x])],
        /* quantised blocks, copy_into, schemas */
        ['quant', "quantized() of bytes of the wrong length", 'throw', fn($t) => $G([new Cast(new Quantized(Buffer::fromString(str_repeat("\1", 7))->view(DType::UInt8, [7]), 'q4_0', [2, 32]), DType::Float32)], $t)->compute([])],
        ['quant', "quantized() of an unknown format", 'throw', fn($t) => new Quantized(Buffer::fromString(str_repeat("\1", 18))->view(DType::UInt8, [18]), 'q9_9', [32])],
        ['quant', "quantized() of a shape not a multiple of the block", 'throw', fn($t) => new Quantized(Buffer::fromString(str_repeat("\1", 18))->view(DType::UInt8, [18]), 'q4_0', [31])],
        ['quant', "quantized() of a shape [2^40, 32]", 'throw', fn($t) => $G([new Cast(new Quantized(Buffer::fromString(str_repeat("\1", 18))->view(DType::UInt8, [18]), 'q4_0', [1 << 40, 32]), DType::Float32)], $t)->compute([])],
        ['quant', "quantize_blocks() of 31 values", 'throw', fn($t) => Skein\quantize_blocks(Buffer::fromString(pack('g*', ...range(1, 31)))->view(DType::Float32, [31]), 'q8_0')],
        ['quant', "quantize_blocks() of NaN", 'any', fn($t) => Skein\quantize_blocks(Buffer::fromString(pack('g*', ...array_fill(0, 32, NAN)))->view(DType::Float32, [32]), 'q8_0')],
        ['quant', "dequantize_blocks() of the wrong length", 'throw', fn($t) => Skein\dequantize_blocks(Buffer::fromString(str_repeat("\1", 5))->view(DType::UInt8, [5]), 'q8_0', [32])],
        ['quant', "new Cast(x, 'nope')", 'throw', fn($t) => new Cast($X(), 'nope')],
        /* bitcast (round 79): only whole-byte integer and floating point dtypes of one size */
        ['dtype', 'new Bitcast(Float32, Float16) (sizes differ)', 'throw', fn($t) => $G([new Bitcast($X(), DType::Float16)], $t)->compute(['x' => $x23()])],
        ['dtype', 'new Bitcast(Float32, Bool)', 'throw', fn($t) => $G([new Bitcast($X(), DType::Bool)], $t)->compute(['x' => $x23()])],
        ['dtype', 'new Bitcast(Float32, Complex64) (sizes differ)', 'throw', fn($t) => $G([new Bitcast($X(), DType::Complex64)], $t)->compute(['x' => $x23()])],
        ['dtype', 'new Bitcast(Float64 x, Complex64)', 'throw', fn($t) => $G([new Bitcast(new Input('x', DType::Float64, [2]), DType::Complex64)], $t)->compute(['x' => Buffer::fromString(pack('e*', 1, 2))->view(DType::Float64, [2])])],
        ['dtype', 'new Bitcast(x, Int4) (packed)', 'throw', fn($t) => $G([new Bitcast($X(), DType::Int4)], $t)->compute(['x' => $x23()])],
        ['dtype', 'new Bitcast(x, Int32) of a [0] input', 'value', fn($t) => $G([new Bitcast(new Input('x', DType::Float32, [0]), DType::Int32)], $t)->compute(['x' => Buffer::fromString('')->view(DType::Float32, [0])])],
        ['dtype', 'new Bitcast(x, Int32) of a [1, 1] input', 'value', fn($t) => $G([new Bitcast(new Input('x', DType::Float32, [1, 1]), DType::Int32)], $t)->compute(['x' => Buffer::fromString(pack('g', 1.5))->view(DType::Float32, [1, 1])])],
        ['quant', 'matmul_nbits() with n = 0, k = -1', 'throw', fn($t) => $G([new MatMulNbits($X(), Buffer::fromString(str_repeat("\1", 16))->view(DType::UInt8, [16]), Buffer::fromString(pack('g', 1))->view(DType::Float32, [1]), null, 0, -1)], $t)->compute(['x' => $x23()])],
        ['quant', 'matmul_nbits() with n, k larger than the weights', 'throw', fn($t) => $G([new MatMulNbits($X(), Buffer::fromString(str_repeat("\1", 16))->view(DType::UInt8, [16]), Buffer::fromString(pack('g', 1))->view(DType::Float32, [1]), null, 1 << 20, 3)], $t)->compute(['x' => $x23()])],
        ['quant', 'copy_into() of a different shape', 'throw', fn($t) => Skein\copy_into(Buffer::fromString(str_repeat("\0", 16))->view(DType::Float32, [4]), $x23())],
        ['quant', 'copy_into() a read-only tensor', 'throw', fn($t) => Skein\copy_into(Buffer::fromString(str_repeat("\0", 24), false)->view(DType::Float32, [2, 3]), $x23())],
        ['quant', 'copy_into() of another dtype', 'value', function ($t) use ($x23) { $d = Buffer::fromString(str_repeat("\0", 12))->view(DType::Float16, [2, 3]); Skein\copy_into($d, $x23()); return [$d]; }],
        ['quant', "op_schema('nope')", 'throw', fn($t) => Skein\op_schema('nope')],
        ['quant', "shard(x, [5, 7, 9])", 'throw', fn($t) => $G([new Shard($X(), [5, 7, 9])], $t)->compute(['x' => $x23()])],
        ['quant', "tap(x, '')", 'any', fn($t) => $G([Skein\tap($X(), '')], $t)->compute(['x' => $x23()])],
    ];
    foreach ($api as [$cat, $label, $exp, $run]) $add($cat, $label, $exp, $run);

    /* Project */
    $dir = sys_get_temp_dir() . '/skein-misuse-' . getmypid();
    $add('project', "new Project(['nope:0' => '1G'])", 'throw', fn($t) => new Skein\Project(['nope:0' => '1G']));
    $add('project', "setBudget(device, 'banana')", 'throw', fn($t) => (new Skein\Project())->setBudget('ggml-cuda:0', 'banana'));
    $add('project', "setBudget(device, fraction: -1)", 'throw', fn($t) => (new Skein\Project())->setBudget('ggml-cuda:0', null, -1.0));
    $add('project', "setBudget(device, '-5G')", 'throw', fn($t) => (new Skein\Project())->setBudget('ggml-cuda:0', '-5G'));
    $add('project', "setBudget(device, '99999999999999999999G')", 'throw', fn($t) => (new Skein\Project())->setBudget('ggml-cuda:0', '99999999999999999999G'));
    $add('project', "setBudget(device, role: 'nope')", 'throw', fn($t) => (new Skein\Project())->setBudget('ggml-cuda:0', '1G', null, null, 'nope'));
    $add('project', 'setRunsPerRound(name, NAN)', 'throw', fn($t) => (new Skein\Project())->setRunsPerRound('m', NAN));
    $add('project', 'setRunsPerRound(name, -1)', 'throw', fn($t) => (new Skein\Project())->setRunsPerRound('m', -1));
    $add('project', 'setHoldWindow(-1)', 'throw', fn($t) => (new Skein\Project())->setHoldWindow(-1.0));
    foreach (['', ',', 'cuda:0=', 'cuda:0=lots', 'cpu=0', 'cpu=101%', 'cpu=-0', 'nope:3', 'cpu:sideways', 'rpc://nowhere:1', ' , cpu', str_repeat('cpu,', 10000) . 'cpu', "cpu=\0G"] as $k => $ds)
        $add('project', 'new Project(devices: ' . json_encode(substr($ds, 0, 40)) . ')', $ds === '' || $ds === str_repeat('cpu,', 10000) . 'cpu' ? 'any' : 'throw', fn($t) => new Skein\Project($ds));
    $add('project', "add(graph, rank: 'nope')", 'throw', fn($t) => (new Skein\Project())->add(new Graph([new Exp($X())]), 'g', 'nope'));
    $add('project', 'one graph added twice, run', 'value', function ($t) use ($X, $x23) { $p = target_project($t); $g = new Graph([new Exp($X())]); $p->add($g, 'a'); $p->add($g, 'a', maxBatch: 2); return $p->compute($g, ['x' => $x23()]); });
    $add('project', "Project::open('/nonexistent')", 'throw', fn($t) => Skein\Project::open('/nonexistent/skein-project'));
    $add('project', 'Project::open() of a file', 'throw', fn($t) => Skein\Project::open(__FILE__));
    foreach (['', '{', '[]', 'null', '{"devices": 5}', '{"devices": {"ggml-cuda:0": {"budget": "banana"}}}', '{"models": [{"path": 5}]}', '{"models": {"a": {"path": "/nonexistent", "rank": "nope"}}}', '{"lease_timeout": -1}', '{"version": 99}', str_repeat('[', 100000)] as $k => $json)
        $add('project', "Project::open() of project.json: " . substr($json, 0, 60), 'any', function ($t) use ($dir, $json, $k) { @mkdir("$dir-p$k", 0777, true); file_put_contents("$dir-p$k/project.json", $json); try { $p = Skein\Project::open("$dir-p$k"); return [$p->explain()]; } finally { @unlink("$dir-p$k/project.json"); @rmdir("$dir-p$k"); } });
    $add('project', "Project::load('/nonexistent')", 'throw', fn($t) => (new Skein\Project())->load('/nonexistent/model'));
    $add('project', "Project::load('') ", 'throw', fn($t) => (new Skein\Project())->load(''));

    /* Trainer::step() */
    $trainer = function (string $t) {
        $model = new Skein\nn\Linear(2, 2, 'points', rng: new Skein\train\Rng(seed: 7));
        $opts = match (true) { $t === 'reference' => ['backend' => 'reference'], $t === 'pjrt' => ['backend' => 'pjrt'], default => ['devices' => ["ggml:$t"]] };
        return new Skein\train\Trainer(...['model' => $model, 'loss' => fn($scores, array $b) => new CrossEntropy($scores, $b['labels']), 'optimizer' => new Skein\train\SGD(lr: 0.1)] + $opts);
    };
    $pts = fn(array $shape, string $kind = 'n') => make_input(['dtype' => 'Float32', 'shape' => $shape, 'kind' => $kind]);
    $lab = fn(array $vals) => Buffer::fromString(pack('q*', ...$vals))->view(DType::Int64, [count($vals)]);
    $tr = [
        ['a batch as it should be', 'value', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2]), 'labels' => $lab([0, 1, 1, 0])])->value]],
        ['points [4, 3] (the wrong width)', 'throw', fn($t) => [$trainer($t)->step(['points' => $pts([4, 3]), 'labels' => $lab([0, 1, 1, 0])])->value]],
        ['labels of another count', 'throw', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2]), 'labels' => $lab([0, 1])])->value]],
        ['labels Float32', 'value', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2]), 'labels' => $pts([4])])->value]],
        ['labels missing', 'throw', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2])])->value]],
        ['an empty batch', 'value', fn($t) => [$trainer($t)->step(['points' => $pts([0, 2]), 'labels' => $lab([])])->value]],
        ['NaN points', 'value', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2], 'nonfinite'), 'labels' => $lab([0, 1, 1, 0])])->value]],
        ['labels out of range (7 of 2 classes)', 'throw', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2]), 'labels' => $lab([0, 7, 1, 0])])->value]],
        ['labels -1', 'value', fn($t) => [$trainer($t)->step(['points' => $pts([4, 2]), 'labels' => $lab([0, -1, 1, 0])])->value]],
        ['points rank 7', 'throw', fn($t) => [$trainer($t)->step(['points' => $pts([1, 1, 1, 1, 1, 4, 2]), 'labels' => $lab([0, 1, 1, 0])])->value]],
        ['points a string', 'throw', fn($t) => [$trainer($t)->step(['points' => 'abc', 'labels' => $lab([0, 1, 1, 0])])->value]],
        ['a batch of 2^40 points (broadcast view)', 'throw', fn($t) => [$trainer($t)->step(['points' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [1 << 40, 2], [0, 1]), 'labels' => $lab([0])])->value]],
    ];
    foreach ($tr as [$label, $exp, $run]) $add('trainer', "Trainer::step(): $label", $exp, $run);

    /* ---- files: corrupt and truncated, for every loader ---- */
    foreach (file_cases($full) as [$label, $exp, $run]) $add('file', $label, $exp, $run);
    return $cases;
}

/* ---- the file cases: a valid file of each format, made once per process, then cut, flipped and with header fields set to wrong values ---- */

function workdir(): string
{
    static $d = null;
    if ($d === null) { $d = sys_get_temp_dir() . '/skein-misuse-' . getmypid(); @mkdir($d, 0777, true); register_shutdown_function(fn() => exec('rm -rf ' . escapeshellarg($d))); }
    return $d;
}

/** the valid files, by format: [path, header length (the bytes before the data)] */
function base_files(): array
{
    static $f = null;
    if ($f !== null) return $f;
    $d = workdir() . '/base';
    @mkdir($d, 0777, true);
    $a = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [4, 6]);
    $b = Buffer::fromString(pack('q*', 5, -7, 9))->view(DType::Int64, [3]);
    $c = Buffer::fromString(pack('e*', ...range(1, 6)))->view(DType::Float64, [6])->convert(DType::Float16);
    Skein\save(['a' => $a], "$d/t.npy");
    Skein\save(['a' => $a, 'b' => $b, 'c' => $c], "$d/t.npz");
    Skein\save(['a' => $a, 'b' => $b, 'c' => $c], "$d/z.npz", ['compress' => true]);
    Skein\save(['a' => $a, 'b' => $b, 'c' => $c], "$d/t.safetensors", ['metadata' => ['k' => 'v']]);
    @mkdir("$d/sharded");
    Skein\save(['a' => $a, 'b' => $b, 'c' => $c], "$d/sharded/model.safetensors", ['max_shard_size' => '100']);
    $X = new Input('x', DType::Float32, [2, 6]);
    Skein\save(new Graph(['y' => new MatMul($X, new Permute($a, [1, 0]))]), "$d/model", ['config' => ['model_type' => 'misuse']]);
    Skein\onnx\save(new Graph(['y' => new Add(new MatMul($X, new Permute($a, [1, 0])), 1.5)]), "$d/m.onnx");
    file_put_contents("$d/t.gguf", gguf_bytes());
    $hf = (getenv('SKEIN_STD') ?: __DIR__ . '/../../bindings/php/skein-std') . '/tests/data/llama-tiny';
    @mkdir("$d/hf");
    foreach (['config.json', 'model.safetensors', 'generation_config.json'] as $n) copy("$hf/$n", "$d/hf/$n");
    $st = file_get_contents("$d/t.safetensors");
    $f = [
        'npy' => ["$d/t.npy", 10 + unpack('v', substr(file_get_contents("$d/t.npy"), 8, 2))[1]],
        'npz' => ["$d/t.npz", 30],
        'npz deflated' => ["$d/z.npz", 30],
        'safetensors' => ["$d/t.safetensors", 8 + unpack('P', substr($st, 0, 8))[1]],
        'safetensors shards' => ["$d/sharded/model.safetensors.index.json", 0],
        'gguf' => ["$d/t.gguf", 64],
        'onnx' => ["$d/m.onnx", 16],
        'saved model' => ["$d/model/config.json", 0],
        'hf model' => ["$d/hf/config.json", 0],
    ];
    return $f;
}

/** a small GGUF file (version 3: two key-values, two tensors: Float32 [6, 4] and Float16 [8]) */
function gguf_bytes(): string
{
    $str = fn(string $s) => pack('P', strlen($s)) . $s;
    $kv = $str('general.architecture') . pack('V', 8) . $str('llama') . $str('general.alignment') . pack('V', 4) . pack('V', 32);
    $ti = $str('token_embd.weight') . pack('V', 2) . pack('PP', 6, 4) . pack('V', 0) . pack('P', 0)
        . $str('output_norm.weight') . pack('V', 1) . pack('P', 8) . pack('V', 1) . pack('P', 96);
    $h = 'GGUF' . pack('V', 3) . pack('PP', 2, 2) . $kv . $ti;
    $h .= str_repeat("\0", (32 - strlen($h) % 32) % 32);
    return $h . pack('g*', ...range(1, 24)) . str_repeat("\0", 0) . str_repeat("\x00\x3c", 8);
}

/** load a file of a format, and every value in it (the tensors' bytes read: a mapped file's pages touched) */
function load_all(string $fmt, string $path)
{
    $out = [];
    switch ($fmt) {
    case 'gguf':
        $w = new Skein\gguf\Weights($path);
        foreach ($w->names() as $name) $out[$name] = $w->quantFormat($name) ? target_project('reference')->compute(new Graph([new Cast($w->quantized($name), DType::Float32)]), [])[0] : contig($w->get($name));
        return $out;
    case 'onnx':
        $g = Skein\onnx\load($path);
        $vals = [];
        foreach ($g->inputs as $n => $in) $vals[$n] = make_input(['dtype' => $in->dtype->name, 'shape' => array_map(fn($d) => $d ?? 2, $in->shape), 'kind' => 'n']);
        return target_project('reference')->compute($g, $vals);
    case 'hf model':
        $m = Skein\models\load(dirname($path));
        return [$m->generate([1, 2, 3], 2)];
    case 'saved model':
        $g = Skein\load(dirname($path));
        $vals = [];
        foreach ($g->inputs as $n => $in) $vals[$n] = make_input(['dtype' => $in->dtype->name, 'shape' => array_map(fn($d) => $d ?? 2, $in->shape), 'kind' => 'n']);
        return target_project('reference')->compute($g, $vals);
    default:
        $info = Skein\tensors_info($path);
        $g = Skein\load($path);
        return ['info' => count($info['tensors'] ?? [])] + target_project('reference')->compute($g, []);
    }
}

/** the file cases: per format, cuts (expect: an exception), flipped bytes (expect: no crash), header fields set wrong (expect: an exception) */
function file_cases(bool $full): array
{
    $fmts = ['npy', 'npz', 'npz deflated', 'safetensors', 'safetensors shards', 'gguf', 'onnx', 'saved model', 'hf model'];
    $c = [];
    /* the file a case changes: the format's main file, or for the shards and models the file named */
    $files = ['safetensors shards' => ['model.safetensors.index.json', 'model-00001-of-00002.safetensors'], 'saved model' => ['config.json', 'model.safetensors'], 'hf model' => ['config.json', 'model.safetensors']];
    foreach ($fmts as $fi => $fmt) {
        foreach ($files[$fmt] ?? [null] as $which) {
            $what = $fmt . ($which ? " ($which)" : '');
            $mutate = function (Closure $change) use ($fmt, $which) {
                return function ($t) use ($fmt, $which, $change) {
                    [$path] = base_files()[$fmt];
                    $d = workdir() . '/case' . ($GLOBALS['misuse_files'] = ($GLOBALS['misuse_files'] ?? 0) + 1);   /* (one name per file: never a cached one's) */
                    exec('rm -rf ' . escapeshellarg($d) . ' && cp -r ' . escapeshellarg(dirname($path)) . ' ' . escapeshellarg($d));
                    $file = $which ? "$d/$which" : "$d/" . basename($path);
                    if (!is_file($file)) { $m = glob("$d/*.safetensors"); sort($m); $file = $which && str_contains($which, '00001') && $m ? $m[0] : $file; }
                    $bytes = file_get_contents($file);
                    file_put_contents($file, $change($bytes));
                    try { return load_all($fmt, "$d/" . basename($path)); } finally { exec('rm -rf ' . escapeshellarg($d)); }
                };
            };
            $c[] = ["$what: as it is", 'value', $mutate(fn($b) => $b)];
            /* cut at: nothing, a byte, 7, 8, 9, every 1/8 of it, one byte short */
            $cuts = $full ? [0, 1, 7, 8, 9, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, -1] : [0, 8, 0.5, -1];
            foreach ($cuts as $at) {
                $exp = $fmt === 'onnx' || ($which && str_ends_with($which, '.json') && ($at < 0 || is_float($at))) ? 'any' : 'throw';   /* (a JSON file one byte short: its newline) */
                $c[] = ["$what: cut at " . (is_float($at) ? ($at * 100) . '%' : ($at < 0 ? 'one byte short' : "$at bytes")), $exp,
                    $mutate(fn($b) => substr($b, 0, is_float($at) ? (int)(strlen($b) * $at) : ($at < 0 ? strlen($b) - 1 : $at)))];
            }
            /* flipped bytes (seeded): in the header, anywhere */
            foreach ($full ? [1, 2, 3, 4, 5, 6, 7, 8] : [1, 2] as $k) {
                $seed = 1000 * $fi + 10 * $k + ($which ? 1 : 0);
                $c[] = ["$what: bytes flipped (seed $seed)", 'any', $mutate(function ($b) use ($seed, $k) {
                    mt_srand($seed);
                    $n = strlen($b);
                    if (!$n) return $b;
                    for ($q = 0; $q < 1 + $k * 2; $q++) { $i = $k % 2 ? mt_rand(0, min($n - 1, 255)) : mt_rand(0, $n - 1); $b[$i] = chr(ord($b[$i]) ^ (1 << mt_rand(0, 7))); }
                    return $b;
                })];
            }
            $c[] = ["$what: a file of zeros of its length", 'throw', $mutate(fn($b) => str_repeat("\0", strlen($b)))];
            $c[] = ["$what: 1 MB of 0xff", 'throw', $mutate(fn($b) => str_repeat("\xff", 1 << 20))];
        }
    }
    /* header fields set wrong, per format */
    $st = fn(array $hdr, string $data = '') => pack('P', strlen($j = json_encode($hdr))) . $j . $data;
    $f32 = pack('g*', ...range(1, 24));
    $sth = fn(array $over) => $st(array_replace_recursive(['a' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]], $over), $f32);
    $raw = [
        'safetensors' => [
            'a header length of 2^63' => pack('P', PHP_INT_MAX) . '{}',
            'a header length past the file' => pack('P', 1000) . '{}',
            'a header length of 0' => pack('P', 0) . $f32,
            'a header of 7 bytes' => "\x05\0\0\0\0\0\0",
            'offsets past the file' => $sth(['a' => ['data_offsets' => [0, 960]]]),
            'offsets end before begin' => $sth(['a' => ['data_offsets' => [96, 0]]]),
            'offsets of 2^63' => $sth(['a' => ['data_offsets' => [PHP_INT_MAX - 10, PHP_INT_MAX]]]),
            'offsets negative' => $sth(['a' => ['data_offsets' => [-96, 0]]]),
            'a shape that does not match the length' => $sth(['a' => ['shape' => [5, 6]]]),
            'a shape whose bytes overflow (2^62 x 4)' => $sth(['a' => ['shape' => [1 << 62, 4]]]),
            'a shape whose element count overflows' => $sth(['a' => ['shape' => [1 << 40, 1 << 40, 1 << 40]]]),
            'a negative dimension' => $sth(['a' => ['shape' => [-4, -6]]]),
            'a shape of rank 64' => $sth(['a' => ['shape' => array_fill(0, 64, 1), 'data_offsets' => [0, 4]]]),
            'a dimension that is a string' => $sth(['a' => ['shape' => ['4', 6]]]),
            'an unknown dtype' => $sth(['a' => ['dtype' => 'F99']]),
            'a dtype that is a number' => $sth(['a' => ['dtype' => 5]]),
            'no data_offsets' => $st(['a' => ['dtype' => 'F32', 'shape' => [4, 6]]], $f32),
            'two tensors over the same bytes' => $sth(['b' => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]]),
            'the header a list' => $st([1, 2, 3], $f32),
            'the header not JSON' => pack('P', 5) . '{{{{{' . $f32,
            'the header nested 100000 deep' => pack('P', 200000) . str_repeat('[', 100000) . str_repeat(']', 100000),
            '__metadata__ not strings' => $sth(['__metadata__' => ['k' => ['nested' => 1]]]),
            '(valid) a name of 1 MB' => $st([str_repeat('n', 1 << 20) => ['dtype' => 'F32', 'shape' => [4, 6], 'data_offsets' => [0, 96]]], $f32),
            '(valid) 20000 tensors of 0 bytes' => $st(array_combine(array_map(fn($i) => "t$i", range(1, 20000)), array_fill(0, 20000, ['dtype' => 'F32', 'shape' => [0], 'data_offsets' => [0, 0]])), ''),
        ],
        'npy' => [
            'a shape of 2^40 x 2^40' => npy("{'descr': '<f4', 'fortran_order': False, 'shape': (1099511627776, 1099511627776), }", $f32),
            'a shape of (24,) and 4 bytes' => npy("{'descr': '<f4', 'fortran_order': False, 'shape': (24,), }", 'abcd'),
            'a negative dimension' => npy("{'descr': '<f4', 'fortran_order': False, 'shape': (-24,), }", $f32),
            'an unknown descr' => npy("{'descr': '<x9', 'fortran_order': False, 'shape': (24,), }", $f32),
            '(valid) fortran order' => npy("{'descr': '<f4', 'fortran_order': True, 'shape': (4, 6), }", $f32),
            '(valid) a big-endian descr' => npy("{'descr': '>f4', 'fortran_order': False, 'shape': (4, 6), }", pack('G*', ...range(1, 24))),
            'an object array' => npy("{'descr': '|O', 'fortran_order': False, 'shape': (2,), }", $f32),
            'a header length past the file' => "\x93NUMPY\x01\x00\xff\xff{'descr'",
            'a version 3 header of length 2^32-1' => "\x93NUMPY\x03\x00\xff\xff\xff\xff{",
            'the header not a dict' => npy("[1, 2, 3]", $f32),
            'a shape of rank 64' => npy("{'descr': '<f4', 'fortran_order': False, 'shape': (" . str_repeat('1,', 64) . "), }", $f32),
            'a dimension 2^63' => npy("{'descr': '<f4', 'fortran_order': False, 'shape': (9223372036854775808,), }", $f32),
        ],
        'gguf' => [
            'a tensor count of 2^62' => gguf_hdr(1 << 62, 0, ''),
            'a key-value count of 2^62' => gguf_hdr(0, 1 << 62, ''),
            'a key of length 2^62' => gguf_hdr(0, 1, pack('P', 1 << 62) . 'k'),
            'a string value of length 2^62' => gguf_hdr(0, 1, pack('P', 1) . 'k' . pack('V', 8) . pack('P', 1 << 62)),
            'an array of 2^62 elements' => gguf_hdr(0, 1, pack('P', 1) . 'k' . pack('V', 9) . pack('V', 4) . pack('P', 1 << 62)),
            'an array of arrays nested 10000 deep' => gguf_hdr(0, 1, pack('P', 1) . 'k' . str_repeat(pack('V', 9) . pack('V', 9) . pack('P', 1), 10000)),
            'an unknown value type' => gguf_hdr(0, 1, pack('P', 1) . 'k' . pack('V', 99) . pack('V', 0)),
            'a tensor of 9 dimensions' => gguf_hdr(1, 0, pack('P', 17) . 'token_embd.weight' . pack('V', 9) . str_repeat(pack('P', 1), 9) . pack('V', 0) . pack('P', 0)),
            'a tensor of 2^40 x 2^40' => gguf_hdr(1, 0, pack('P', 17) . 'token_embd.weight' . pack('V', 2) . pack('PP', 1 << 40, 1 << 40) . pack('V', 0) . pack('P', 0)),
            'a tensor past the file' => gguf_hdr(1, 0, pack('P', 17) . 'token_embd.weight' . pack('V', 1) . pack('P', 8) . pack('V', 0) . pack('P', 1 << 40)),
            'a tensor of an unknown type' => gguf_hdr(1, 0, pack('P', 17) . 'token_embd.weight' . pack('V', 1) . pack('P', 8) . pack('V', 999) . pack('P', 0)),
            'a quantised tensor of 31 values' => gguf_hdr(1, 0, pack('P', 17) . 'token_embd.weight' . pack('V', 1) . pack('P', 31) . pack('V', 2) . pack('P', 0)),
            'an alignment of 0' => gguf_hdr(1, 1, pack('P', 17) . 'general.alignment' . pack('V', 4) . pack('V', 0) . pack('P', 17) . 'token_embd.weight' . pack('V', 1) . pack('P', 8) . pack('V', 0) . pack('P', 0)),
            'version 99' => 'GGUF' . pack('V', 99) . pack('PP', 0, 0),
        ],
    ];
    /* (valid) files: the values must be the ones written (fortran order: the values in column order) */
    $want = ['(valid) fortran order' => array_merge(...array_map(fn($i) => array_map(fn($j) => (float)(1 + $i + 4 * $j), range(0, 5)), range(0, 3))), '(valid) a big-endian descr' => array_map('floatval', range(1, 24))];
    foreach ($raw as $fmt => $list) foreach ($list as $label => $bytes)
        $c[] = ["$fmt: $label", str_starts_with($label, '(valid)') ? (isset($want[$label]) ? 'check' : 'any') : 'throw', function ($t) use ($fmt, $bytes, $label, $want) {
            $p = workdir() . '/raw' . ($GLOBALS['misuse_files'] = ($GLOBALS['misuse_files'] ?? 0) + 1) . '.' . $fmt;
            file_put_contents($p, $bytes);
            try {
                $r = load_all($fmt, $p);
                if (!isset($want[$label])) return $r;
                $got = array_map('floatval', array_merge(...host(array_values(array_filter($r, fn($v) => $v instanceof Tensor))[0])->toArray()));
                return ['check' => $got === $want[$label], 'got' => array_slice($got, 0, 8)];
            } finally { @unlink($p); }
        }];
    /* the shard index and the model directories */
    $idx = fn(array $j) => function ($t) use ($j) {
        $d = workdir() . '/idx' . md5(json_encode($j));
        @mkdir($d);
        [$p] = base_files()['safetensors shards'];
        foreach (glob(dirname($p) . '/*.safetensors') as $f) copy($f, "$d/" . basename($f));
        file_put_contents("$d/model.safetensors.index.json", json_encode($j));
        try { return load_all('safetensors shards', "$d/model.safetensors.index.json"); } finally { exec('rm -rf ' . escapeshellarg($d)); }
    };
    $c[] = ['safetensors shards: a weight_map naming a missing file', 'throw', $idx(['weight_map' => ['a' => 'nope.safetensors']])];
    $c[] = ['safetensors shards: a weight_map naming ../../etc/passwd', 'throw', $idx(['weight_map' => ['a' => '../../../../etc/passwd']])];
    $c[] = ['safetensors shards: a weight_map naming a tensor not in its file', 'throw', $idx(['weight_map' => ['zzz' => 'model-00001-of-00002.safetensors']])];
    $c[] = ['safetensors shards: weight_map a list', 'throw', $idx(['weight_map' => [1, 2]])];
    $c[] = ['safetensors shards: no weight_map', 'throw', $idx(['metadata' => []])];
    $cfg = fn(string $which, $over) => function ($t) use ($which, $over) {
        [$p] = base_files()[$which];
        $d = workdir() . '/cfg' . md5($which . json_encode($over));
        exec('rm -rf ' . escapeshellarg($d) . ' && cp -r ' . escapeshellarg(dirname($p)) . ' ' . escapeshellarg($d));
        $j = json_decode(file_get_contents("$d/config.json"), true);
        file_put_contents("$d/config.json", is_string($over) ? $over : json_encode(array_replace_recursive($j, $over)));
        try { return load_all($which, "$d/config.json"); } finally { exec('rm -rf ' . escapeshellarg($d)); }
    };
    foreach (['hidden_size' => [0, -64, 1 << 40, 'big', 63], 'num_hidden_layers' => [0, -1, 1 << 30], 'num_attention_heads' => [0, 3, -2], 'vocab_size' => [0, 1 << 40, 5], 'intermediate_size' => [0, 1 << 40], 'rms_norm_eps' => [-1, 'x'], 'rope_theta' => [0, -1], 'max_position_embeddings' => [0, -1], 'model_type' => ['nope', 5]] as $key => $vals)
        foreach ($vals as $v) $c[] = ["hf model: config.json $key = " . json_encode($v), 'throw', $cfg('hf model', [$key => $v])];
    $c[] = ['hf model: config.json a list', 'throw', $cfg('hf model', '[1]')];
    $c[] = ['saved model: config.json skein section a string', 'throw', $cfg('saved model', ['skein' => 'x'])];
    $c[] = ['saved model: config.json skein nodes garbage', 'throw', $cfg('saved model', ['skein' => ['nodes' => [[99, 'x', -5]]]])];
    $c[] = ['saved model: config.json skein nodes empty', 'throw', $cfg('saved model', ['skein' => ['nodes' => []]])];
    $c[] = ['saved model: config.json skein a node reading itself', 'throw', $cfg('saved model', ['skein' => ['nodes' => [['op' => 'add', 'operands' => [0, 0]]]]])];
    return $c;
}

function npy(string $dict, string $data): string
{
    $h = $dict . str_repeat(' ', (64 - (10 + strlen($dict) + 1) % 64) % 64) . "\n";
    return "\x93NUMPY\x01\x00" . pack('v', strlen($h)) . $h . $data;
}

function gguf_hdr(int $ntensors, int $nkv, string $rest): string
{
    return 'GGUF' . pack('V', 3) . pack('PP', $ntensors, $nkv) . $rest . str_repeat("\0", 64);
}

/* ---- the modes ---- */

$mode = $argv[1] ?? '';
if ($mode === 'list') {
    foreach (misuse_cases($argv[2] ?? 'fast') as $i => $c) printf("%5d %-10s %-6s %s\n", $i, $c['cat'], $c['expect'], $c['label']);
    exit(0);
}
if ($mode === 'run') {
    [, , $out, $target, $set] = $argv;
    @mkdir($out, 0777, true);
    $log = "$out/" . preg_replace('/\W/', '_', $target) . '.jsonl';
    $cur = "$out/" . preg_replace('/\W/', '_', $target) . '.current';
    $done = [];
    if (is_file($log)) foreach (file($log) as $l) if ($j = json_decode($l, true)) $done[$j['id']] = true;
    $cases = misuse_cases($set);
    $only = getenv('MISUSE_CASES') ? array_map('intval', explode(',', getenv('MISUSE_CASES'))) : null;
    error_reporting(E_ALL & ~E_DEPRECATED);
    set_error_handler(fn($no, $str) => throw new ErrorException($str, 0, $no));
    $t0 = microtime(true);
    foreach ($cases as $id => $c) {
        if (isset($done[$id]) || ($only !== null && !in_array($id, $only, true))) continue;
        file_put_contents($cur, (string)$id);
        mt_srand((int)(getenv('MISUSE_SEED') ?: 1) * 1000003 + $id);   /* (each case its own values, whatever ran before it in this process) */
        $r = ['id' => $id];
        $s = microtime(true);
        try {
            $v = ($c['run'])($target);
            if (is_array($v) && isset($v['skip'])) $r += ['status' => 'skip', 'why' => $v['skip']];
            else $r += ['status' => 'ok', 'value' => digest($v)];
        } catch (Throwable $e) {
            $r += ['status' => 'exc', 'class' => get_class($e), 'msg' => substr($e->getMessage(), 0, 300)];
        }
        $r['s'] = round(microtime(true) - $s, 3);
        file_put_contents($log, json_encode($r, JSON_PARTIAL_OUTPUT_ON_ERROR | JSON_INVALID_UTF8_SUBSTITUTE) . "\n", FILE_APPEND);
        @unlink($cur);
        gc_collect_cycles();
    }
    fprintf(STDERR, "misuse: %d cases on %s in %.1f s\n", count($cases), $target, microtime(true) - $t0);
    echo "done\n";
    exit(0);
}
if ($mode === 'report') {
    [, , $out, $set] = $argv;
    $cases = misuse_cases($set);
    $res = [];
    foreach (glob("$out/*.jsonl") as $f) {
        $t = basename($f, '.jsonl');
        foreach (file($f) as $l) if ($j = json_decode($l, true)) $res[$t][$j['id']] = $j;
    }
    $targets = array_keys($res);
    usort($targets, fn($a, $b) => ($b === 'reference') <=> ($a === 'reference') ?: strcmp($a, $b));
    $loose = false;
    $same = function ($a, $b) use (&$same, &$loose): bool {
        if (is_array($a) && isset($a['dtype'], $a['shape'], $a['v'])) {
            if (!is_array($b) || ($b['dtype'] ?? null) !== $a['dtype'] || ($b['shape'] ?? null) !== $a['shape'] || count($b['v']) !== count($a['v'])) return false;
            $exact = !in_array($a['dtype'], ['Float64', 'Float32', 'Float16', 'BFloat16'], true) && !str_starts_with($a['dtype'], 'Float');
            $big = 0.0;
            foreach ($a['v'] as $x) if (is_float($x) || is_int($x)) $big = max($big, abs($x));
            foreach ($a['v'] as $i => $x) {
                $y = $b['v'][$i];
                if (is_string($x) || is_string($y)) { if ($x !== $y) return false; continue; }
                if ($exact && $loose && abs($x) > 16777216) continue;   /* (ggml: integers in Int32 or Float32, exact below 2^24: README-PHP) */
                if ($exact ? $x != $y : abs($x - $y) > TOL * max(1.0, $big)) return false;
            }
            return true;
        }
        if (is_array($a)) { if (!is_array($b) || array_keys($a) !== array_keys($b)) return false; foreach ($a as $k => $v) if (!$same($v, $b[$k])) return false; return true; }
        if (is_float($a) || is_float($b)) return is_numeric($a) && is_numeric($b) && abs($a - $b) <= TOL * max(1.0, abs($a));
        return $a === $b;
    };
    $empty = function ($v) use (&$empty): bool {
        if (is_array($v) && isset($v['shape'], $v['v'])) return in_array(0, $v['shape'], true);
        if (!is_array($v)) return false;   /* (no results at all: nothing made) */
        foreach ($v as $e) if (!$empty($e)) return false;
        return true;
    };
    $bugs = []; $counts = [];
    foreach ($cases as $id => $c) {
        $ref = $res['reference'][$id] ?? null;
        foreach ($targets as $t) {
            $r = $res[$t][$id] ?? null;
            if ($r === null) continue;
            $st = $r['status'];
            $counts[$c['cat']][$t][$st] = ($counts[$c['cat']][$t][$st] ?? 0) + 1;
            $why = null; $loose = str_starts_with($t, 'ggml');
            if (in_array($st, ['crash', 'hang', 'fatal', 'sanitizer'], true)) $why = "$st: " . ($r['msg'] ?? '');
            elseif ($st === 'ok' && $c['expect'] === 'throw' && !($c['cat'] === 'huge' && $empty($r['value']))) $why = 'returned a result where it must fail';   /* (huge: a result of no values is right) */
            elseif ($c['expect'] === 'check' && $st === 'ok' && !($r['value']['check'] ?? false)) $why = 'wrong values: ' . json_encode($r['value']['got'] ?? null);
            elseif ($st === 'ok' && $c['expect'] === 'value' && $t !== 'reference' && $ref) {
                if ($ref['status'] === 'exc') $why = 'accepted what the reference refuses (' . $ref['class'] . ': ' . substr($ref['msg'], 0, 120) . ')';
                elseif ($ref['status'] === 'ok' && !$same($ref['value'], $r['value'])) $why = 'a result that differs from the reference\'s';
            }
            if ($why) $bugs[] = sprintf("%-14s #%d [%s] %s: %s", $t, $id, $c['cat'], $c['label'], $why);
        }
    }
    $n = count($cases);
    printf("misuse fuzzer (%s set, seed %d): %d cases, targets: %s\n", $set, (int)(getenv('MISUSE_SEED') ?: 1), $n, implode(', ', $targets));
    ksort($counts);
    foreach ($counts as $cat => $per) {
        printf("  %-12s", $cat);
        foreach ($targets as $t) { $p = $per[$t] ?? []; ksort($p); printf("  %s: %s", $t, implode(' ', array_map(fn($k, $v) => "$v $k", array_keys($p), $p))); }
        echo "\n";
    }
    foreach ($targets as $t) { $m = $n - count($res[$t]); if ($m) printf("  %s: %d cases with no result\n", $t, $m); }
    printf("bugs: %d\n", count($bugs));
    foreach ($bugs as $b) echo "  $b\n";
    exit($bugs ? 1 : 0);
}
fwrite(STDERR, "usage: misuse.php run <out> <target> <fast|full> | report <out> <fast|full> | list <fast|full>\n");
exit(2);
