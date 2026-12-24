--TEST--
Round 61: classes only (no operation functions in Skein\); a class for every operation (the gradient, multi-result and control-flow ones too); the results of an operation of several as properties; Scan, WhileLoop, Cond, CustomVjp with callables; withOperands(); Operation without a public constructor; Cast to 'q8_1' and Quantized
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Operation, Input, Op, MatMul, Add, Sum, Less, Tanh, Maximum, Scan, WhileLoop, Cond, CustomVjp, AttentionKv, Adamw, Quantized, Cast};
use function Skein\grad;
function D(array $v, array $s): Tensor { return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, $s); }
function F(array $s, float $start = 0.1): Tensor { $v = []; for ($i = 0; $i < array_product($s); $i++) $v[] = $start + 0.01 * $i; return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s); }
function I(array $v, array $s): Tensor { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $s); }
function J($e): string { return json_encode(($e instanceof Expression ? $e->compute() : $e)->toArray(), JSON_PRESERVE_ZERO_FRACTION); }
function E(callable $f): string { try { $r = $f(); return is_object($r) ? get_class($r) : var_export($r, true); } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } }
/** the classes of the nodes of a recipe, walking ->operands */
function classes(Expression $e): array { $seen = []; $out = []; $st = [$e]; while ($st) { $x = array_pop($st); if (!$x instanceof Expression || isset($seen[spl_object_id($x)])) continue; $seen[spl_object_id($x)] = $x; $out[substr(get_class($x), 6)] = 1; foreach ($x->operands as $o) $st[] = $o; } ksort($out); return array_keys($out); }

echo "-- no operation functions; the functions that build no recipe stay\n";
foreach (['matmul', 'add', 'sum', 'cast', 'topk', 'quantize', 'quantized', 'attention_kv', 'adamw', 'scan_loop', 'while_loop_op', 'cond_op', 'custom_vjp_op', 'philox', 'clamp', 'shard'] as $f) if (function_exists("Skein\\$f")) echo "still a function: $f\n";
foreach (['grad', 'tap', 'op_schema', 'eager', 'load', 'save', 'tensors_info', 'copy_into', 'quantize_blocks', 'dequantize_blocks', 'backends', 'devices', 'devices_fingerprint', 'setup_async', 'reset_async', 'waiter', 'onnx\load', 'onnx\save'] as $f) if (!function_exists("Skein\\$f")) echo "missing: $f\n";
$ops = array_filter(get_declared_classes(), fn($c) => is_subclass_of($c, Operation::class));
foreach (Op::cases() as $c) if (!in_array($c, [Op::External, Op::Result, Op::Input, Op::Callback, Op::Tensor, Op::TopkValues, Op::TopkIndices], true) && !class_exists('Skein\\' . ($c === Op::Matmul ? 'MatMul' : ($c === Op::MatmulNbits ? 'MatMulNbits' : $c->name)))) echo "no class: {$c->name}\n";
echo count($ops), " operation classes\n";

echo "-- Operation has no public constructor and stays sealed\n";
echo E(fn() => new Operation()), "\n";
echo E(fn() => eval('return new class extends Skein\Operation { public function __construct() {} };')), "\n";
echo E(fn() => (new ReflectionClass(Operation::class))->getConstructor()->isPrivate()), "\n";

echo "-- argument errors name the class\n";
echo E(fn() => new MatMul(F([2, 2]), [])), "\n";
echo E(fn() => new Sum(F([2]), axis: 'x')), "\n";
echo E(fn() => new Skein\Reshape(F([2]))), "\n";
echo E(fn() => new Skein\Softmax(F([2]), 'x')), "\n";
echo E(fn() => new Scan('nope', [], 1)), "\n";
echo E(fn() => new Cast(F([2]), 'q4_0')), "\n";
echo E(fn() => new Quantized(F([2]), 'q9', [32])), "\n";

echo "-- new classes: Topk, Dim, Constant\n";
$x = F([2, 3]);
echo J(new Skein\Topk($x, 2)), ' ', J((new Skein\Topk($x, 2, largest: false))->indices), "\n";
$s = new Input('s', DType::Float32, [null, 3]);
$d = $s->shape[0];
echo get_class($d), ' ', $d->op->name, ' ', J((new Skein\Dim($s, 0))->withInputs(['s' => $x])), ' ', get_class((new Skein\Dim($x, -1))), ' ', J(new Skein\Dim($x, -1)), "\n";
$c = ($s + 1)->operands[1];
echo get_class($c), ' ', json_encode($c->attributes), ' ', get_class(new Skein\Constant(2.5)), ' ', J((new Skein\Constant(2.5)) * F([2])), "\n";

echo "-- an operation of several results is its first; properties name each\n";
$kv = new AttentionKv(F([1, 1, 16]), F([1, 1, 16]), F([1, 1, 16]), F([1, 2, 4, 8]), F([1, 2, 4, 8]), I([0], [1]), 2, 2);
echo get_class($kv), ' ', $kv->op->name, ' ', count($kv->operands), ' ', json_encode(array_keys($kv->results)), "\n";
var_dump($kv->y === $kv, $kv->kCache instanceof AttentionKv, $kv->kCache->vCache === $kv->vCache, $kv->vCache->y === $kv, $kv->results['kCache'] === $kv->kCache);
echo json_encode($kv->shape->toArray()), ' ', json_encode($kv->kCache->shape->toArray()), "\n";
$a = new Adamw(F([2]), F([2], 0.5), F([2]), F([2]), F([], 1.0));
echo json_encode(array_keys($a->results)), ' ', get_class($a->v), "\n";
$m = new MatMul(F([2, 2]), F([2, 2]));
echo json_encode(array_keys($m->results)), ' ', var_export($m->results['y'] === $m, true), ' ', json_encode(array_keys((new Skein\CrossEntropy(F([2, 3]), I([0, 1], [2])))->results)), "\n";

echo "-- every node grad() makes is its operation's class\n";
$q = new Input('q', DType::Float32, [1, 2, 4, 8]); $k = new Input('k', DType::Float32, [1, 2, 4, 8]); $v = new Input('v', DType::Float32, [1, 2, 4, 8]);
$g = grad(new Sum(new Skein\Attention($q, $k, $v)), ['q' => $q, 'k' => $k, 'v' => $v]);
echo implode(' ', array_map(fn($e) => get_class($e), $g)), ' ', get_class($g['q']->dk), ' ', json_encode(array_keys($g['v']->results)), "\n";
/* a result read again is the same node and object (round 61: each read of a grad()-made node's result made a new Result node) */
var_dump($g['q']->dk === $g['q']->dk, $g['q']->results['dv'] === $g['v'], $g['k']->dk === $g['k']);
$xi = new Input('x', DType::Float32, [2, 3]); $w = new Input('w', DType::Float32, [3]);
foreach (['Softmax' => new Skein\Softmax($xi), 'RmsNorm' => new Skein\RmsNorm($xi, $w), 'Silu' => new Skein\Silu($xi), 'CrossEntropy' => new Skein\CrossEntropy($xi, I([0, 2], [2]))] as $n => $e) {
    $gx = grad(new Sum($e), ['x' => $xi])['x'];
    echo $n, ': ', in_array($n . 'Grad', classes($gx), true) ? $n . 'Grad' : 'missing', "\n";
}
$gr = grad(new Sum(new Skein\Rope($q, I([0, 1, 2, 3], [4]), 10000.0)), ['q' => $q])['q'];
echo 'Rope: ', in_array('RopeGrad', classes($gr), true) ? 'RopeGrad' : 'missing', "\n";
$gw = grad(new Sum(new Skein\RmsNorm($xi, $w)), ['x' => $xi, 'w' => $w]);
echo get_class($gw['w']), ' ', in_array('RmsNormGrad', classes($gw['w']), true) ? 'dw from RmsNormGrad' : '?', "\n";

echo "-- every node an ONNX import makes is its operation's class\n";
$M = __DIR__ . '/onnx/models/ops/';
foreach (['topk' => ['Topk'], 'if_else' => ['Cond'], 'loop_scan_outputs' => ['Scan'], 'matmul_nbits_4' => ['MatMulNbits']] as $f => $want) {
    $cls = [];
    foreach (Skein\onnx\load("$M$f.onnx")->outputs as $o) if ($o instanceof Expression) $cls = array_merge($cls, classes($o));
    echo $f, ': ', implode(' ', array_intersect($want, $cls)), "\n";
}

echo "-- Scan, WhileLoop, Cond, CustomVjp: the callables' forms; results keyed as given\n";
$wt = D([1, 2, 3, 4, 5, 6], [3, 2]);
$h0 = D([0.5, -0.25], [2]);
$sc = new Scan(fn(array $c, callable $row) => [['h' => new Tanh($c['h'] + $row($wt))], ['y' => $c['h'] * 2.0, 'z' => new Sum($c['h'])]], ['h' => $h0], 3);
echo get_class($sc), ' ', $sc->op->name, ' ', json_encode(array_keys($sc->carries)), ' ', json_encode(array_keys($sc->values)), ' ', var_export($sc === $sc->values['y'], true), ' ', var_export($sc === $sc->carries['h'], true), "\n";   /* (the object: the first stacked value) */
echo J($sc->carries['h']), ' ', J($sc->values['y']), ' ', J($sc->values['z']), ' ', var_export($sc->values['z']->values['y'] === $sc, true), "\n";
$nv = new Scan(fn(array $c, callable $row) => [['h' => $c['h'] * 2.0], []], ['h' => $h0], 3);   /* (no values: the object is the first carry) */
echo var_export($nv === $nv->carries['h'], true), ' ', J($nv), "\n";
$rv = new Scan(fn(array $c, callable $row) => [['h' => $c['h'] * 0.5 + $row($wt)], ['y' => $c['h']]], ['h' => $h0], 3, true);
echo J($rv->carries['h']), ' ', J($rv->values['y']), ' ', J(grad(new Sum($rv->carries['h']) + new Sum($rv->values['y']), ['h0' => $h0])['h0']), "\n";
$kept = null;
$ks = new Scan(function (array $c, callable $row) use (&$kept) { $kept = $row; return [$c, []]; }, ['h' => $h0], 3);   /* (a row function kept: an error after the body) */
echo get_class($kept), ' ', E(fn() => $kept($wt)), "\n";
echo E(fn() => new Scan(fn($c, $row) => [['h' => $row(D([1, 2], [2, 1]))], []], ['h' => $h0], 3)), "\n";
echo E(fn() => new Scan(fn($c, $row) => [['g' => $c['h']], []], ['h' => $h0], 3)), "\n";
$x0 = D([1.0], []);
$wl = new WhileLoop(fn($c) => new Less($c['x'], 100.0), fn($c) => ['x' => $c['x'] * 3.0, 'n' => $c['n'] + 1.0], ['x' => $x0, 'n' => D([0.0], [])], 10);
echo get_class($wl), ' ', json_encode(array_keys($wl->carries)), ' ', J($wl->carries['x']), ' ', J($wl->carries['n']), ' ', J(grad($wl, ['x0' => $x0])['x0']), "\n";
echo E(fn() => new WhileLoop(fn($c) => new Less($c['x'], 1.0), fn($c) => ['y' => $c['x']], ['x' => $x0])), "\n";
$c1 = new Cond(new Less(D([1.0], []), 2.0), fn($o) => $o['a'] * 2.0, fn($o) => $o['a'] - 1.0, ['a' => $h0]);
echo get_class($c1), ' ', json_encode(array_keys($c1->results)), ' ', J($c1), ' ', var_export($c1->results[0] === $c1, true), "\n";
$c2 = new Cond(new Less(D([3.0], []), 2.0), fn($o) => ['u' => $o['a'] * 2.0, 'v' => new Sum($o['a'])], fn($o) => ['u' => $o['a'] - 1.0, 'v' => new Sum($o['a']) * 10.0], ['a' => $h0]);
echo json_encode(array_keys($c2->results)), ' ', J($c2->results['u']), ' ', J($c2->results['v']), ' ', J(grad(new Sum($c2), ['a' => $h0])['a']), "\n";
echo E(fn() => new Cond(new Less(1, 2), fn($o) => ['a' => $o['a']], fn($o) => ['b' => $o['a']], ['a' => $h0])), "\n";
$v1 = new CustomVjp(fn($a) => $a['x'] * $a['x'], fn($a, $out, $ct) => ['x' => $ct * 100.0], ['x' => $h0]);
echo get_class($v1), ' ', json_encode(array_keys($v1->results)), ' ', J($v1), ' ', J(grad(new Sum($v1), ['x' => $h0])['x']), "\n";
$v2 = new CustomVjp(fn($a) => ['p' => $a['x'] * 2.0, 'q' => new Sum($a['x'])], fn($a, $out, $ct) => ['x' => $ct['p'] * 3.0 + $ct['q']], ['x' => $h0]);
echo json_encode(array_keys($v2->results)), ' ', J($v2->results['p']), ' ', J($v2->results['q']), ' ', J(grad(new Sum($v2->results['p']) + $v2->results['q'], ['x' => $h0])['x']), "\n";
/** a gradient function that makes the operation it is the gradient of: an error at a depth no real nesting reaches, not the end of memory */
function rec61(array $a): CustomVjp { return new CustomVjp(fn($a) => $a['x'] * 2.0, fn($a, $o, $ct) => ['x' => rec61($a)], $a); }
echo E(fn() => rec61(['x' => $h0])), "\n";

echo "-- regression: the value of a gradient through a reverse scan, and of a Cond, as a string (eager) crashed\n";
echo (string)grad(new Sum($rv->carries['h']), ['h0' => $h0])['h0'], "\n", (string)$c1, "\n";

echo "-- withOperands(): the same operation and settings over other operands\n";
$mi = new MatMul(new Input('a', DType::Float32, [2, 3]), new Input('b', DType::Float32, [3, 4]), Skein\Precision::Highest);
$m2 = $mi->withOperands([F([2, 3]), F([3, 5])]);
echo get_class($m2), ' ', json_encode($m2->shape->toArray()), ' ', J($m2) === J(new MatMul(F([2, 3]), F([3, 5]), Skein\Precision::Highest)) ? 'same' : 'differs', "\n";
$ad = $xi + 1;
echo J($ad->withOperands([F([2, 3]), 2])), ' ', get_class($ad->operands[1]), "\n";
$k2 = $kv->kCache->withOperands($kv->operands);
echo get_class($k2), ' ', J($k2) === J($kv->kCache) ? 'kCache again' : '?', "\n";
$in = new Input('z');
var_dump($in->withOperands([]) === $in);
class Relu61 extends Expression { public function __construct(Expression|Tensor $x) { parent::__construct(new Maximum($x, 0.0)); } }
$r = new Relu61(D([-1, 2], [2]));
$r2 = $r->withOperands([D([3, -4], [2]), 0.0]);
echo get_class($r2), ' ', J($r2), "\n";
$cw = $c1->withOperands($c1->operands);
echo get_class($cw), ' ', J($cw), "\n";
echo E(fn() => $mi->withOperands([F([2, 3])])), "\n";
echo E(fn() => $mi->withOperands([F([2, 3]), F([4, 5])])), "\n";

echo "-- Cast to 'q8_1'; Quantized, the class of block-quantised tensors\n";
$q8 = new Cast(F([1, 32]), 'q8_1');
echo get_class($q8), ' ', $q8->attributes['dtype'], ' ', json_encode(round((new Cast($q8, DType::Float32))->compute()->toArray()[0][31], 3)), "\n";
$qz = new Quantized(Skein\quantize_blocks(F([2, 32]), 'q8_0'), 'q8_0', [2, 32]);
$cq = new Cast($qz, DType::Float32);
echo get_class($qz), ' ', $qz->op->name, ' ', var_export($qz->dtype, true), ' ', json_encode($qz->shape->toArray()), ' ', var_export($cq->operands[0] === $qz, true), ' ', round($cq->compute()->toArray()[1][0], 3), "\n";
?>
--EXPECT--
-- no operation functions; the functions that build no recipe stay
92 operation classes
-- Operation has no public constructor and stays sealed
Error: Call to private Skein\Operation::__construct() from global scope
Error: Skein\Operation is sealed: Skein\Operation@anonymous cannot extend it (an operation is one node of Skein's; extend Skein\Expression to build your own)
true
-- argument errors name the class
TypeError: Skein\MatMul::__construct(): Argument #2 ($b) must be of type Buffers\TensorAggregate|string|null, array given
TypeError: Skein\Sum::__construct(): Argument #2 ($axis) must be of type array|int|null, string given
ArgumentCountError: Skein\Reshape::__construct() expects exactly 2 arguments, 1 given
TypeError: Skein\Softmax::__construct(): Argument #2 ($axis) must be of type int, string given
TypeError: Skein\Scan::__construct(): Argument #1 ($body) must be of type callable, string given
ValueError: Skein\Cast::__construct(): Argument #2 ($dtype) must be a Buffers\DType or 'q8_1' (the one block format Skein quantises into)
ValueError: Skein\Quantized::__construct(): Argument #2 ($format) must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4, q2_0, q1_0, iq4_nl, iq4_xs, iq3_s
-- new classes: Topk, Dim, Constant
[[0.11999999731779099,0.10999999940395355],[0.15000000596046448,0.14000000059604645]] [[0,1],[0,1]]
Skein\Dim Dim 2 Skein\Dim 3
Skein\Constant {"value":1} Skein\Constant [0.25,0.2750000059604645]
-- an operation of several results is its first; properties name each
Skein\AttentionKv AttentionKv 6 ["y","kCache","vCache"]
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
[1,1,16] [1,2,4,8]
["p","m","v"] Skein\Adamw
["y"] true ["loss"]
-- every node grad() makes is its operation's class
Skein\AttentionGrad Skein\AttentionGrad Skein\AttentionGrad Skein\AttentionGrad ["dq","dk","dv"]
bool(true)
bool(true)
bool(true)
Softmax: SoftmaxGrad
RmsNorm: RmsNormGrad
Silu: SiluGrad
CrossEntropy: CrossEntropyGrad
Rope: RopeGrad
Skein\RmsNormGrad dw from RmsNormGrad
-- every node an ONNX import makes is its operation's class
topk: Topk
if_else: Cond
loop_scan_outputs: Scan
matmul_nbits_4: MatMulNbits
-- Scan, WhileLoop, Cond, CustomVjp: the callables' forms; results keyed as given
Skein\Scan Scan ["h"] ["y","z"] true false
[0.9999876917092759,0.9999983366043472] [[1.0,-0.5],[1.8102965072897328,1.8827510769945748],[1.9983785064365798,1.9997958198288965]] [0.25,1.8465237921421538,1.9990871631327383] true
true [4.0,-2.0]
[3.8125,5.46875] [[5.625,6.9375],[5.25,5.875],[0.5,-0.25]] [1.875,1.875]
Closure Error: A Scan's row function works while its body is traced, not after
ValueError: Skein\Scan: a stacked tensor of [3, ...] expected, [2, 1] given
ValueError: Skein\Scan: the body must return the carries under the keys of $init
Skein\WhileLoop ["x","n"] 243.0 5.0 243.0
ValueError: Skein\WhileLoop: the body must return the carries under the keys of $init
Skein\Cond [0] [1.0,-0.5] true
["u","v"] [-0.5,-1.25] 2.5 [1.0,1.0]
ValueError: Skein\Cond: both branches must return the same keys
Skein\CustomVjp [0] [0.25,0.0625] [100.0,100.0]
["p","q"] [1.0,-0.5] 0.25 [4.0,4.0]
LogicException: Skein\CustomVjp: nested 32 deep; does the gradient function make the operation it is the gradient of?
-- regression: the value of a gradient through a reverse scan, and of a Cond, as a string (eager) crashed
Skein\Expression(scan) [0.125,0.125]
Skein\Expression(cond) [1.0,-0.5]
-- withOperands(): the same operation and settings over other operands
Skein\MatMul [2,5] same
[[2.0999999046325684,2.109999895095825,2.119999885559082],[2.130000114440918,2.140000104904175,2.1500000953674316]] Skein\Constant
Skein\AttentionKv kCache again
bool(true)
Skein\Maximum [3.0,0.0]
Skein\Cond [1.0,-0.5]
ValueError: The operation has 2 operands, 1 given
ValueError: matmul(): shapes [2, 3] and [4, 5] do not match (3 vs 4)
-- Cast to 'q8_1'; Quantized, the class of block-quantised tensors
Skein\Cast q8_1 0.41
Skein\Quantized Tensor NULL [2,32] true 0.42
