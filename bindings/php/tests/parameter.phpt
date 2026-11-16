--TEST--
Parameter (numbers training may change; not a hole) and classes that extend Expression (layers, docs/glossary.md): a layer becomes the expression it built, what it is built from lives as long as it does, Parameters fill their own holes (and of one name are no error), holes of one name are, getTensor(), withInputs() to reuse weights
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Expression, Input, Parameter, Graph};
use Skein\{Add, MatMul, Maximum, PermuteDims};
function F(array $v, array $s) { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s); }
function J($t) { return json_encode($t->toArray()); }
/* a layer: x W^T, W ones (or $w); its hole x [any, in] unless given an input (an Expression or the hole's name) */
final class Lin extends Expression
{
    public Parameter $weight;
    public function __construct(int $in, int $out, Expression|string|null $input = null, float $w = 1.0)
    {
        $this->weight = new Parameter(F(array_fill(0, $in * $out, $w), [$out, $in]), 'weight');
        $x = $input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, [null, $in]);
        parent::__construct(new MatMul($x, new PermuteDims($this->weight, [1, 0])));
    }
}
final class Unbuilt extends Expression { public function __construct() {} }

$h = new Lin(2, 3);
$h = new Maximum($h, 0.0);           // the first layer is dropped here: its Parameter lives on in the expression
$y = new Lin(3, 1, $h);
gc_collect_cycles();
echo J($y->compute(['x' => F([1, 2], [1, 2])])), ' ', get_class($y), ' ', $y instanceof Buffers\TensorInterface ? 'a TensorInterface' : '?', "\n";
echo get_class($y->operands[0]->operands[0]), ' ', $y->operands[0]->operands[0]->weight->name, "\n";   // walking finds the layer object
$g = new Graph(['y' => $y]);
echo json_encode(array_keys($g->inputs)), ' ', json_encode(array_map(fn($p) => $p->name, $g->parameters)), "\n";   // two Parameters named 'weight': no error
$y->weight->value = F([2, 2, 2], [1, 3]);
echo J($g->compute(['x' => F([1, 2], [1, 2])])[0]), "\n";   // the new numbers, the same plan
echo J($g->eager(['x' => F([1, 2], [1, 2])])['y']), ' ', $g->findNonFinite(['x' => F([1, 2], [1, 2])])['found'] ? 'non-finite' : 'finite', "\n";   // eager and the finder: the Parameters' numbers too
/* getTensor(): computed when there are no holes, else the holes named */
try { (new Lin(2, 2))->getTensor(); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
$p = new Parameter(F([3], [1]), 'p');
echo J(($p * 2)->getTensor()), ' ', J(($p * 2)->compute(['p' => F([5], [1])])), ' ', J(($p * 2)->withInputs(['p' => 1.5])->getTensor()), "\n";   // by its name: replaced
/* two holes of one name: an error that says what to do; one hole shared: no error */
try { (new Add(new Lin(2, 1), new Lin(2, 1)))->compute(['x' => F([1, 2], [1, 2])]); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
$x = new Input('x', DType::Float32, [null, 2]);
echo J((new Add(new Lin(2, 1, $x), new Lin(2, 1, $x, 2.0)))->compute(['x' => F([1, 2], [1, 2])])), "\n";
/* weight reuse: the same Parameters on another input */
$l = new Lin(2, 1, 'a', 3.0);
$z = $l->withInputs(['a' => F([1, 1], [1, 2])]);
$l->weight->value = F([4, 4], [1, 2]);
echo J($z->getTensor()), "\n";
/* two Parameters of one name replaced by that name: ambiguous */
try { (new Add(new Lin(2, 1, $x), new Lin(2, 1, $x)))->compute(['x' => F([1, 2], [1, 2]), 'weight' => F([1, 1], [1, 2])]); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
/* misuse: a layer that did not build, an Input as a layer's expression, a Parameter of something not a Tensor */
try { new Add(new Unbuilt(), 1); } catch (Error $e) { echo $e->getMessage(), "\n"; }
try { new class extends Expression { public function __construct() { parent::__construct(new Input('q')); } }; } catch (Error $e) { echo preg_replace('/^\S*@anonymous\S*:?/', 'class@anonymous:', $e->getMessage()), "\n"; }
try { new Parameter(new stdClass()); } catch (TypeError $e) { echo $e->getMessage(), "\n"; }
$p->value = F([1, 2], [2]);   // another shape: an error that names it, not a crash
try { ($p * 2)->getTensor(); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
$p->value = F([3], [1]);
/* a cycle through a Parameter (its update reads it) is collected */
$before = memory_get_usage();
for ($i = 0; $i < 200; $i++) { $q = new Parameter(F(array_fill(0, 256, 1.0), [256]), 'm', false); $q->update = $q * 0.5; unset($q); }
gc_collect_cycles();
echo memory_get_usage() - $before < 100000 ? "cycles collected\n" : "leaked " . (memory_get_usage() - $before) . "\n";
var_dump($y->weight->trainable, $p->update);
?>
--EXPECT--
[[9]] Lin a TensorInterface
Lin weight
["x"] ["weight","weight"]
[[18]]
[[18]] finite
getTensor(): the Expression has open holes ('x'): fill them with compute([...]) or withInputs([...])
[6] [10] 3
Two different inputs are named 'x': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it
[[9]]
[[8]]
Two Parameters of this graph are named 'weight': give the one to replace by its object (withInputs() of the expression that reads it), or name them apart
This Unbuilt was not built: its constructor must pass the Expression it built to parent::__construct()
class@anonymous: an Input cannot be a layer's expression itself (a layer computes something of its input)
Skein\Parameter::__construct(): Argument #1 ($value) must be of type Buffers\Tensor, stdClass given
The Parameter 'p' is float32 [1]; its value now is float32 [2] (a Parameter's dtype and shape are fixed: make a new one)
cycles collected
bool(true)
NULL
