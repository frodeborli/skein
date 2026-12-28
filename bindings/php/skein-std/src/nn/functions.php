<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The Parameters of a model by name (PyTorch's state_dict names) and loading their numbers. The layers are classes (Skein\nn\Linear, Conv2d,
 * ...); the layers as plain compositions over given weights are the classes of Skein\nn\functional (torch.nn.functional: functional\Conv2d,
 * functional\MseLoss, ...).
 */

namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Cast, Contiguous, Expression, Graph, Parameter};

/**
 * The Parameters of what $of computes (an Expression, a Graph, or a list of Expressions), by name, as PyTorch's state_dict names them: by the
 * property path that holds them, found by walking the public properties (and arrays of them) of the classes that extend Expression ($this->conv1
 * holds a Conv2d: conv1.weight; $this->blocks[0]->fc: blocks.0.fc.weight), in the order they are declared; a Parameter made with a name keeps
 * it (name: overrides the path). Then the Parameters only the recipe reads (its operands, a scan's body): their own names, else "parameter.<n>".
 * Two Parameters of one name are an error that names them. $trainable: only those (true) or only the others (false); null: all.
 *
 * @return array<string, Parameter>
 */
function parameters(Expression|Graph|array $of, ?bool $trainable = null): array
{
    $outs = $of instanceof Graph ? array_values(array_filter($of->outputs, fn($e) => $e instanceof Expression)) : ($of instanceof Expression ? [$of] : array_values($of));
    static $props = [];   // per class: its public properties declared in userland (a layer's, a model's)
    $named = new \SplObjectStorage();   // Parameter => its name
    $seen = new \SplObjectStorage();
    $walk = function (mixed $v, string $path) use (&$walk, &$props, $named, $seen) {
        if (is_array($v)) { foreach ($v as $k => $x) $walk($x, $path === '' ? (string)$k : "$path.$k"); return; }
        if ($v instanceof Parameter) { if (!$named->offsetExists($v)) $named[$v] = $v->name ?? $path; return; }
        if (!$v instanceof Expression || $seen->offsetExists($v)) return;
        $seen[$v] = true;
        $props[$v::class] ??= (new \ReflectionClass($v))->isUserDefined() ? array_map(fn(\ReflectionProperty $p) => $p->getName(), array_filter((new \ReflectionClass($v))
            ->getProperties(\ReflectionProperty::IS_PUBLIC), fn(\ReflectionProperty $p) => $p->getDeclaringClass()->isUserDefined() && !$p->isStatic())) : [];
        foreach ($props[$v::class] as $k) if (isset($v->$k)) $walk($v->$k, $path === '' ? $k : "$path.$k");
    };
    foreach ($outs as $o) $walk($o, '');
    /* the rest: what the recipe reads (operands; a Parameter's update; a scan's body through the Graph) */
    $stack = array_reverse($outs);
    $visited = new \SplObjectStorage();
    $rest = [];
    while ($stack) {
        $e = array_pop($stack);
        if ($visited->offsetExists($e)) continue;
        $visited[$e] = true;
        if ($e instanceof Parameter) { if (!$named->offsetExists($e)) $rest[] = $e; if ($e->update !== null) $stack[] = $e->update; continue; }
        foreach (array_reverse($e->operands) as $o) if ($o instanceof Expression) $stack[] = $o;
    }
    foreach (($of instanceof Graph ? $of : new Graph($outs))->parameters as $p) if (!$named->offsetExists($p) && !in_array($p, $rest, true)) $rest[] = $p;
    $k = 0;
    foreach ($rest as $p) $named[$p] = $p->name ?? 'parameter.' . $k++;
    $r = [];
    foreach ($named as $p) {
        $n = $named[$p];
        if (isset($r[$n])) throw new \ValueError("parameters(): two Parameters are named '$n': name them apart (hold the layers in properties of their own, or give them names: new Linear(8, 16, name: 'fc1'))");
        $r[$n] = $p;
    }
    /* a model's Parameters that the recipe does not read (a layer held but not used): theirs too, as PyTorch lists every module's */
    return $trainable === null ? $r : array_filter($r, fn(Parameter $p) => $p->trainable === $trainable);
}

/**
 * @return array<string, Tensor> the numbers of the Parameters of $of by name (parameters()), without an Rng's seed and counter ("rng.seed",
 * "rng.offset": the random numbers' state, not the model's; Trainer::save() keeps them): PyTorch's state_dict()
 */
function state_dict(Expression|Graph|array $of): array
{
    return array_map(fn(Parameter $p) => $p->value, internal\model_parameters($of));
}

/** sets the Parameters of $of (as state_dict() names them) from $values or a safetensors file: load_into(); PyTorch's load_state_dict() */
function load_state_dict(Expression|Graph|array $of, array|string $values, bool $strict = true): void
{
    load_into(internal\model_parameters($of), $values, $strict);
}

/**
 * Sets the numbers of the Parameters $params (name => Parameter) from $values (name => Tensor) or a safetensors file (a PyTorch state_dict saved
 * with safetensors), each copied into memory of its own in the Parameter's dtype, on the device the Parameter's value is on. $strict: every Parameter given a value, and no value without one.
 */
function load_into(array $params, array|string $values, bool $strict = true): void
{
    if (is_string($values)) {
        $w = new \Skein\safetensors\Weights($values);
        $values = [];
        foreach ($w->names() as $n) $values[$n] = $w->get($n);
    }
    if ($strict && ($missing = array_diff_key($params, $values))) throw new \ValueError('load(): no value for ' . implode(', ', array_keys($missing)));
    if ($strict && ($extra = array_diff_key($values, $params))) throw new \ValueError('load(): no place for ' . implode(', ', array_keys($extra)));
    foreach (array_intersect_key($values, $params) as $n => $t) {
        $p = $params[$n];
        $want = $p->value->shape->toArray();
        if ($t->shape->toArray() !== $want) throw new \ValueError("load(): '$n' is [" . implode(', ', $t->shape->toArray()) . '], the Parameter [' . implode(', ', $want) . ']');
        $p->assign(internal\placed_like(\Buffers\Buffer::fromString((new Cast(new Contiguous($t), $p->value->dtype))->compute()->buffer->toString())->view($p->value->dtype, $want), $p->value));
    }
}
