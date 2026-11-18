--TEST--
Round 63: a user's class extending Expression with its own __get, __set, __isset and __unset: Expression's properties (op, operands, attributes, name, dtype, shape, ndim) stay Skein's (on PHP 8.3 they are served through magic methods the user's would replace), the user's magic methods serve every other name; sealed classes and Graph unchanged
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Expression, Graph, Input, Tanh, Op};

class Magic extends Expression
{
    public array $log = [];
    private array $extra = [];
    public function __construct() { parent::__construct(new Tanh(new Input('x', DType::Float32, [2, 3]))); }
    public function __get($n) { $this->log[] = "get $n"; return $this->extra[$n] ?? "user:$n"; }
    public function __set($n, $v) { $this->log[] = "set $n"; $this->extra[$n] = $v; }
    public function __isset($n) { $this->log[] = "isset $n"; return isset($this->extra[$n]); }
    public function __unset($n) { $this->log[] = "unset $n"; unset($this->extra[$n]); }
}
class Plain extends Expression
{
    public function __construct() { parent::__construct(new Tanh(new Input('x', DType::Float32, [4]))); }
}
function err(callable $f): string { try { $f(); return 'no error'; } catch (Error $e) { return 'Error'; } }

$m = new Magic();
echo json_encode([$m->shape->toArray(), $m->ndim, $m->dtype->name, $m->op === Op::Tanh, count($m->operands), $m->attributes, $m->name]), "\n";
echo json_encode([isset($m->shape), isset($m->name), empty($m->ndim), $m->shape?->toArray(), $m->name ?? 'no name']), "\n";
echo json_encode($m->log), " (Skein's properties never reach the user's magic)\n";
echo $m->foo, "\n";
$m->foo = 42;
echo json_encode([$m->foo, isset($m->foo), isset($m->bar)]), "\n";
unset($m->foo);
echo json_encode([isset($m->foo), $m->log]), "\n";
echo json_encode([err(fn() => $m->shape = 1), err(function () use ($m) { unset($m->ndim); })]), " (Skein's properties are read-only)\n";
echo json_encode($m->shape->toArray()), "\n";

$p = new Plain();
echo json_encode([$p->shape->toArray(), $p->dtype->name, isset($p->ndim), $p->op === Op::Tanh]), "\n";

$t = new Tanh(new Input('y', DType::Float64, [5]));
echo json_encode([$t->shape->toArray(), $t->dtype->name, isset($t->shape), err(fn() => $t->shape = 1)]), "\n";
$g = new Graph(['out' => $m]);
echo json_encode([array_keys($g->outputs), array_keys($g->inputs)]), "\n";
?>
--EXPECT--
[[2,3],2,"Float32",true,1,[],null]
[true,false,false,[2,3],"no name"]
[] (Skein's properties never reach the user's magic)
user:foo
[42,true,false]
[false,["get foo","set foo","get foo","isset foo","isset bar","unset foo","isset foo"]]
["Error","Error"] (Skein's properties are read-only)
[2,3]
[[4],"Float32",true,true]
[[5],"Float64",true,"Error"]
[["out"],["x"]]
