<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use Skein\{Arange, Bitcast, BroadcastTo, Cast, Concat, Contiguous, Flip, Full, Max, Pad, Permute, Prod, Reshape, ScatterAdd, ScatterMax, ScatterMin, Slice, Sum, Take, UpdateSlice, Where};
/* Helper of numpy_fuzz.py: builds every case's inputs and expression tree from the JSON spec, computes it with the reference backend
 * and prints {dtype, shape, hex} or {error} per case. */
$cases = json_decode(file_get_contents($argv[1]), true);
$out = [];

function dt(string $n): DType { return constant("Buffers\\DType::$n"); }
function dec($v) {   // floats travel as hex bits, ints as ints
    if (is_array($v) && isset($v['f'])) return $v['f'] === 'nan' ? NAN : unpack('E', hex2bin($v['f']))[1];
    return $v;
}

function dyn($v, array $inputs, array &$bind, bool $use_inputs) {   // {"dimof": tree}: the first dimension of that tree, an Expression when it is symbolic
    if (is_array($v) && isset($v['dimof'])) { $t = $v['dimof']; $t['declare'] = [null]; return build($t, $inputs, $bind, $use_inputs)->shape[0]; }
    return dec($v);
}
function dyns(array $l, array $inputs, array &$bind, bool $use_inputs): array { $o = []; foreach ($l as $v) $o[] = dyn($v, $inputs, $bind, $use_inputs); return $o; }

function build(array $n, array $inputs, array &$bind, bool $use_inputs) {
    switch ($n['t']) {
    case 'in':
        $t = $inputs[$n['i']];
        if (!$use_inputs) return $t;
        $name = "in{$n['i']}";
        $bind[$name] = $t;
        $shape = $n['declare'] ?? null;
        return new Input($name, $n['typed'] ? $t->dtype : null, $shape);
    case 'scalar': return dec($n['v']);
    }
    $a = [];
    foreach ($n['args'] as $x) $a[] = build($x, $inputs, $bind, $use_inputs);
    $at = $n['attrs'] ?? [];
    $op = $n['op'];
    if (!empty($n['operator'])) {
        switch ($op) {
        case 'add': return $a[0] + $a[1];
        case 'sub': return $a[0] - $a[1];
        case 'mul': return $a[0] * $a[1];
        case 'div': return $a[0] / $a[1];
        case 'remainder': return $a[0] % $a[1];
        case 'pow': return $a[0] ** $a[1];
        case 'neg': return -$a[0];
        }
    }
    switch ($op) {
    case 'reshape': return new Reshape($a[0], dyns($at['shape'], $inputs, $bind, $use_inputs));
    case 'index': $ix = $a[0] instanceof Buffers\Tensor ? new Contiguous($a[0]) : $a[0]; return $ix[$at['i']];
    case 'scatter_add': return new ScatterAdd($a[0], $a[1], $a[2], $at['axis']);
    case 'scatter_max': return new ScatterMax($a[0], $a[1], $a[2], $at['axis']);
    case 'scatter_min': return new ScatterMin($a[0], $a[1], $a[2], $at['axis']);
    case 'permute': return new Permute($a[0], $at['axes']);
    case 'broadcast_to': return new BroadcastTo($a[0], dyns($at['shape'], $inputs, $bind, $use_inputs));
    case 'slice': return new Slice($a[0], array_map(fn($r) => array_map(fn($x) => is_array($x) ? $a[$x['arg']] : $x, $r), $at['ranges']));
    case 'pad': return new Pad($a[0], $at['widths'], dec($at['value']));
    case 'flip': return new Flip($a[0], $at['axes']);
    case 'update_slice': return new UpdateSlice($a[0], $a[1], $at['start']);
    case 'where': return new Where($a[0], $a[1], $a[2]);
    case 'cast': return new Cast($a[0], dt($at['dtype']));
    case 'bitcast': return new Bitcast($a[0], dt($at['dtype']));
    case 'sum': return new Sum($a[0], $at['axis'], $at['keepdims']);
    case 'max': return new Max($a[0], $at['axis'], $at['keepdims']);
    case 'prod': return new Prod($a[0], $at['axis'], $at['keepdims']);
    case 'take': return new Take($a[0], $a[1], $at['axis']);
    case 'topk_values': return new Skein\Topk($a[0], $at['k'], $at['axis'], $at['largest']);
    case 'topk_indices': return (new Skein\Topk($a[0], $at['k'], $at['axis'], $at['largest']))->indices;
    case 'concat': return new Concat($a, $at['axis']);
    case 'full': return new Full(dyns($at['shape'], $inputs, $bind, $use_inputs), dec($at['value']), isset($at['dtype']) ? dt($at['dtype']) : null);
    case 'arange': return new Arange(dyn($at['start'], $inputs, $bind, $use_inputs), isset($at['stop']) ? dyn($at['stop'], $inputs, $bind, $use_inputs) : null, dyn($at['step'], $inputs, $bind, $use_inputs), isset($at['dtype']) ? dt($at['dtype']) : null);
    }
    $class = 'Skein\\' . str_replace('_', '', ucwords($op, '_'));   /* (the other operations by name: floor_divide is Skein\FloorDivide) */
    return new $class(...$a);
}

function mk_inputs(array $c): array {
    $inputs = [];
    foreach ($c['inputs'] as $in) {
        $buf = Buffer::fromString(hex2bin($in['hex']));
        $inputs[] = $buf->view(dt($in['dtype']), $in['shape'], $in['strides'], $in['offset']);
    }
    return $inputs;
}
function bytes_of(Buffers\Tensor $t): string { return bin2hex((new Contiguous($t))->compute()->buffer->toString()); }

/* FUZZ_INTO: the same expression computed into a fresh tensor, a strided one and an input of the expression (in place) must give what compute() gave */
/* FUZZ_ASYNC: the same expression computed inside a fiber with a waiter set (asynchronously, on a backend that can) must give the bytes compute() gave; with compute() and computeInto() */
function in_fiber(callable $fn) {
    static $set = false;
    if (!$set) { Skein\setup_async(fn($s) => Fiber::suspend($s)); $set = true; }
    $f = new Fiber($fn);
    $s = $f->start();
    while (!$f->isTerminated()) {
        $r = [$s]; $w = $e = null;
        stream_select($r, $w, $e, 10);
        $s = $f->resume();
    }
    return $f->getReturn();
}
/** BG_OPTS: a JSON object, the backend's options (e.g. {"target":"cuda:0"}) */
function backend_opts(): array { return getenv('BG_OPTS') ? json_decode(getenv('BG_OPTS'), true, 8, JSON_THROW_ON_ERROR) : []; }
/** where the graphs run: a project on BG_BACKEND with BG_OPTS (and $more options), else the default */
function on(array $more = []): Skein\Project
{
    static $p = [];
    if (!getenv('BG_BACKEND')) return Skein\Project::default();
    return $p[json_encode($more)] ??= new Skein\Project(backend: getenv('BG_BACKEND'), options: backend_opts() + $more);
}
/** a result that a device backend left on its device is read back */
function on_host(Buffers\Tensor $r): Buffers\Tensor { return $r->buffer->device->hostAccessible ? $r : $r->to(Buffers\CpuDevice::get()); }
function check_async(array $c, Buffers\Tensor $r): void {
    $want = bytes_of($r);
    $ins = mk_inputs($c);
    $bind = [];
    $e = build($c['tree'], $ins, $bind, !empty($c['use_inputs']));
    if (!is_object($e) || $e instanceof Buffers\Tensor) return;
    $g = new Graph(['y' => $e]);
    $p = on(['async_min_ns' => 0]);
    $p->compute($g, $bind);   // the first run of a graph is synchronous
    $got = in_fiber(fn() => $p->compute($g, $bind)[0]);
    if (bytes_of($got) !== $want) throw new Error("compute in a fiber differs from compute");
    $dt = $r->dtype;
    if ($dt->byteSize()) {
        $shape = $r->shape->toArray();
        $dst = (new Buffer(\max(1, (int)array_product($shape)) * $dt->byteSize()))->view($dt, $shape);
        in_fiber(fn() => $p->computeInto($g, ['y' => $dst], $bind));
        if (bytes_of($dst) !== $want) throw new Error("computeInto in a fiber differs from compute");
    }
}

function check_into(array $c, Buffers\Tensor $r): void {
    $dt = $r->dtype;
    if (!$dt->byteSize()) return;
    $shape = $r->shape->toArray();
    $n = (int)array_product($shape);
    $want = bytes_of($r);
    foreach (['fresh', 'strided', 'alias'] as $mode) {
        $ins = mk_inputs($c);
        $bind = [];
        $e = build($c['tree'], $ins, $bind, !empty($c['use_inputs']));
        if ($mode === 'fresh') $dst = (new Buffer(\max(1, $n) * $dt->byteSize()))->view($dt, $shape);
        elseif ($mode === 'strided') {
            $strides = []; $acc = 2;
            for ($i = count($shape) - 1; $i >= 0; $i--) { $strides[$i] = $acc; $acc *= \max(1, $shape[$i]); }
            ksort($strides);
            $dst = (new Buffer((2 * \max(1, $n) + 2) * $dt->byteSize()))->view($dt, $shape, array_values($strides));
        } else {
            $dst = null;
            foreach ($c['inputs'] as $j => $in) {
                if ($in['strides'] === null && $in['offset'] == 0 && $in['dtype'] === $dt->name && $in['shape'] === $shape) { $dst = $ins[$j]; break; }
            }
            if (!$dst) continue;
        }
        $g = new Graph(['y' => $e]);
        on()->computeInto($g, ['y' => $dst], $bind);
        if (bytes_of($dst) !== $want) throw new Error("computeInto ($mode) differs from compute");
    }
}

foreach ($cases as $c) {
    try {
        $inputs = mk_inputs($c);
        $bind = [];
        $use_inputs = !empty($c['use_inputs']);
        $e = build($c['tree'], $inputs, $bind, $use_inputs);
        if ($e instanceof Buffers\Tensor) { $r = $e; }
        elseif (!is_object($e)) { throw new Error("tree is a scalar"); }
        elseif (!empty($c['graph']) || getenv('BG_BACKEND')) {
            $g = new Graph(['y' => $e]);
            [$r] = on()->compute($g, $bind);
            $r = on_host($r);
        }
        else { $r = $e->compute($bind); }
        if (getenv('FUZZ_INTO') && is_object($e) && !($e instanceof Buffers\Tensor)) check_into($c, $r);
        if (getenv('FUZZ_ASYNC') && is_object($e) && !($e instanceof Buffers\Tensor)) check_async($c, $r);
        $out[] = ['dtype' => $r->dtype->name, 'shape' => $r->shape->toArray(), 'hex' => bin2hex($r->buffer->toString())];
    } catch (Throwable $t) {
        if (getenv('BG_BACKEND') && (str_contains($t->getMessage(), 'cannot run this graph') || str_contains($t->getMessage(), 'cannot translate'))) { $out[] = ['unsupported' => $t->getMessage()]; continue; }
        $out[] = ['error' => get_class($t) . ': ' . $t->getMessage()];
    }
}
echo json_encode($out);
