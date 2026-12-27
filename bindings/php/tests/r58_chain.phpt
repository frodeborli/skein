--TEST--
Round 58: the chain (Expression::__construct / Expression::of): the start (an Expression, a Tensor, a name, null, a Closure with and without parameters), stages (a Closure: a Callback; an Expression of one open hole), the errors at build that name the holes, a Closure that takes Expressions refused; Callback: its result's type, a recipe it returns computed at once, the warnings, gradients stop at it, save() refuses it; unnamed Inputs; withInputs() by name, by object and renaming; Parameter::assign()
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Parameter, Callback, MatMul, Add, Mul, Sigmoid, Clamp, Permute, Graph};
use Skein\Sum;
function F(array $v, array $s) { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s); }
function J($t) { return json_encode($t->toArray()); }
function E(callable $f) { try { $r = $f(); return is_object($r) ? ($r instanceof Tensor ? J($r) : get_class($r)) : var_export($r, true); } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } }
set_error_handler(function ($no, $msg) { echo "warning: ", preg_replace('/^.*?\(\): /', '', $msg), "\n"; return true; });

// a class of its own, built with the chain (the design's Linear)
final class Lin extends Expression
{
    public readonly Parameter $weight;
    public readonly ?Parameter $bias;
    public function __construct(int $in, int $out, Expression|Tensor|string|null $input = null, bool $bias = true)
    {
        $this->weight = new Parameter(F(range(1, $in * $out), [$out, $in]));
        $this->bias = $bias ? new Parameter(F(array_fill(0, $out, 0.5), [$out])) : null;
        $chain = [new MatMul(null, new Permute($this->weight, [1, 0]))];
        if ($bias) $chain[] = new Add(null, $this->bias);
        parent::__construct($input ?? 'x', ...$chain);
    }
}
// a Despeckle-style class: a Callback (PHP on the numbers) and a fixed Clamp stage
final class Despeckle extends Expression
{
    public int $calls = 0;
    public function __construct(Tensor|string|null $img = null)
    {
        parent::__construct($img ?? 'img', $this->despeckle(...), new Clamp(null, 0.0, 1.0));
    }
    private function despeckle(Tensor $img): Tensor
    {
        $this->calls++;
        $v = $img->toArray();
        foreach ($v as $i => $x) if ($x > 5) $v[$i] = ($v[$i - 1] ?? 0) + 0.25;
        return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [count($v)]);
    }
}
$l = new Lin(2, 3);
echo get_class($l), ' ', $l->op->name, ' ', J($l->compute(['x' => F([1, 1], [1, 2])])), ' ', implode(',', array_keys((new Graph(['y' => $l]))->inputs)), "\n";
echo J((new Lin(2, 3, F([1, 1], [1, 2]), bias: false))->getTensor()), "\n";
echo J((new Lin(3, 1, new Lin(2, 3)))->compute(['x' => F([1, 0], [1, 2])])), "\n";   // composing
$d = new Despeckle();
echo J($d->compute(['img' => F([0.1, 9, 0.3, -2], [4])])), ' ', J($d->compute(['img' => F([0.5, 0.5, 7, 0.2], [4])])), ' calls ', $d->calls, "\n";
echo J((new Despeckle(F([0.1, 9], [2])))->getTensor()), "\n";
// starts: a Tensor, null (an unnamed hole), a Closure with parameters (holes after them), a Closure without (a data source, called each compute)
echo J(Expression::of(F([1, 2], [2]), new Mul(null, 3))->getTensor()), "\n";
$k = 0;
$src = Expression::of(function () use (&$k): Tensor { $k++; return F([$k, $k], [2]); }, new Add(null, 1.0));
echo 'built: called ', $k, ' times; ', J($src->getTensor()), ' ', J($src->getTensor()), ' (called ', $k, " times: once per compute, never at build, round 59)\n";
$two = Expression::of(fn(Tensor $img, Tensor $mask): Tensor => F([array_sum($img->toArray()) * array_sum($mask->toArray())], [1]));
echo implode(',', array_keys((new Graph(['y' => $two]))->inputs)), ' ', J($two->compute(['img' => F([1, 2], [2]), 'mask' => F([3], [1])])), "\n";
$u = new Input();
$silu = new Mul($u, new Sigmoid($u));   // one hole used twice
echo J(Expression::of(F([0, 1], [2]), $silu)->getTensor()), "\n";
// errors at build: a stage of several or no holes, a Closure that takes an Expression, a wrong item
echo E(fn() => Expression::of('x', new MatMul(null, null))), "\n";
echo E(fn() => Expression::of('x', new Add(new Input('p'), new Input('q')), new Mul(null, 2))), "\n";
echo E(fn() => Expression::of('x', new Mul(F([1], [1]), 2))), "\n";
echo E(fn() => Expression::of('x', fn(Expression $e) => $e)), "\n";
echo E(fn() => Expression::of('x', 5)), "\n";
echo E(fn() => Expression::of('')), "\n";
// a callback: its output's type (the first input's, or declared), a recipe it returns computed at once, what it may not return
$cb = new Callback(fn(Tensor $t) => new Mul($t, 2.0));
echo get_class($cb), ' ', $cb->op->name, ' ', $cb->dtype?->name ?? 'null', ' ', J($cb->compute(['t' => F([1, 2], [2])])), "\n";
$decl = new Callback(fn(Tensor $t) => Buffer::fromString(pack('q', 7))->view(DType::Int64, [1]), dtype: DType::Int64, shape: [1]);
echo $decl->dtype->name, ' ', J($decl->compute(['t' => F([1], [1])])), "\n";
echo E(fn() => new Callback(fn($t) => $t, fn($g) => $g)), "\n";
echo E(fn() => Expression::of('x', fn(Tensor $t) => 5)->compute(['x' => F([1], [1])])), "\n";
echo E(fn() => Expression::of('x', fn(Tensor $t) => new Mul($t, new Input('q')))->compute(['x' => F([1], [1])])), "\n";
echo E(fn() => Expression::of('x', function (Tensor $t) { throw new RuntimeException('its own error'); })->compute(['x' => F([1], [1])])), "\n";
// warnings: a recipe of the same structure several runs in a row (once); a recipe that reads Parameters
$w = new Parameter(F([2], [1]));
$rep = Expression::of('x', fn(Tensor $t) => new Mul($t, 3.0));
for ($i = 1; $i <= 4; $i++) echo J($rep->compute(['x' => F([$i], [1])])), "\n";
echo J(Expression::of('x', fn(Tensor $t) => new Mul($t, $w))->compute(['x' => F([5], [1])])), "\n";
// gradients stop at a callback; save() refuses a graph with one
$y = new Sum(Expression::of(new Input('x', DType::Float32, [1]), new Mul(null, $w), fn(Tensor $t) => $t));
[$gw] = Skein\grad($y, [$w]);
echo J($gw->getTensor()), ' (zero: the gradient stops at the callback)', "\n";
// (an unsupported operation, not a bad value: Error, with libskein's status as its code)
try { Skein\save(new Graph(['y' => $y]), sys_get_temp_dir() . '/r58_chain_' . getmypid() . '.skein'); echo "saved\n"; }
catch (Throwable $e) { echo get_class($e), ' (code Skein\E_UNSUPPORTED: ', var_export($e->getCode() === Skein\E_UNSUPPORTED, true), '): ', $e->getMessage(), "\n"; }
// unnamed holes: open at compute, an error that asks for a name; filled by a chain, or withInputs() by the Input itself
$h = new Input();
echo E(fn() => (new Add($h, 1))->compute()), "\n";
echo E(fn() => (new Add($h, 1))->getTensor()), "\n";
$by = new SplObjectStorage();
$by[$h] = F([4], [1]);
echo J((new Add($h, 1))->withInputs($by)->getTensor()), ' ', var_export($h->name, true), "\n";
$ren = new SplObjectStorage();
$ren[$h] = 'named';
echo implode(',', array_keys((new Graph(['y' => (new Add($h, 1))->withInputs($ren)]))->inputs)), ' ', implode(',', array_keys((new Graph(['y' => (new Add(null, 1))->withInputs(['a' => 'z'])]))->inputs)), "\n";
echo E(fn() => new Input('#x')), "\n";
// Parameter: its own class (not an Input), its numbers, an optional name, assign() checks the shape
$p = new Parameter(F([1, 2], [2]));
var_dump($p instanceof Input, $p->name, (new Parameter(F([1], [1]), 'fc.weight'))->name);
$p->assign(Buffer::fromString(pack('e*', 5, 6))->view(DType::Float64, [2]));
echo $p->value->dtype->name, ' ', J((new Add($p, 0))->getTensor()), "\n";
echo E(fn() => $p->assign(F([1, 2, 3], [3]))), "\n";
?>
--EXPECT--
Lin Add [[3.5,7.5,11.5]] x
[[3,7,11]]
[[25.5]]
[0.10000000149011612,0.3499999940395355,0.30000001192092896,0] [0.5,0.5,0.75,0.20000000298023224] calls 2
[0.10000000149011612,0.3499999940395355]
[3,6]
built: called 0 times; [2,2] [3,3] (called 2 times: once per compute, never at build, round 59)
img,mask [9]
[0,0.7310585975646973]
ValueError: Stage 1 of the chain has 2 open holes ('a', 'b'): a stage needs exactly one, which the result before it fills (fill the others first with withInputs(), or share one Input)
ValueError: Stage 1 of the chain has 2 open holes ('p', 'q'): a stage needs exactly one, which the result before it fills (fill the others first with withInputs(), or share one Input)
ValueError: Stage 1 of the chain has no open hole: nothing for the result before it to fill (a stage is an Expression of one hole, or a Closure)
ValueError: This Closure takes an Expression (parameter $e): it builds a recipe, it is not a callback; call it directly instead ($this->f() rather than $this->f(...)), so what it builds becomes a stage of the chain
TypeError: Skein\Expression::of(): Argument #2 must be a Closure or an Expression, int given
ValueError: Skein\Expression::of(): Argument #1 ($start) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "" is not one
Skein\Callback Callback null [2,4]
Int64 [7]
ValueError: Skein\Callback::__construct(): Argument #2 ($gradient) is not yet supported: gradients stop at a callback (round 58)
TypeError: A callback returns a Buffers\Tensor, or an Expression without holes (computed at once); int given
ValueError: The callback returned an Expression with open holes ('q'): a callback's result is computed at once, so it can have none (a stage of the chain fills its hole with the result before it)
RuntimeException: its own error
[3]
[6]
warning: The callback returned a recipe of the same structure 3 runs in a row: it is built and computed on every run; call the method directly with () instead of (...) to build it once into the chain (faster, and trainable)
[9]
[12]
warning: The callback returned an Expression that reads Parameters: they are not trained through a callback (gradients stop at it); build it as a stage of the chain instead
[10]
[0] (zero: the gradient stops at the callback)
Error (code Skein\E_UNSUPPORTED: true): save(): the graph has a callback (the program's own code): it cannot be saved
ValueError: An unnamed Input is still open at compute: give the Input a name (new Input('x')) and fill it by that name, or fill it before: in a chain, or with withInputs() by the Input itself
ValueError: getTensor(): the Expression has open holes (an unnamed Input: give the Input a name): fill them with compute([...]) or withInputs([...])
[5] NULL
named z
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "#x" is not one
bool(false)
NULL
string(9) "fc.weight"
Float32 [5,6]
ValueError: Skein\Parameter::assign(): Argument #1 ($value) must have the Parameter's shape [2], given [3]
