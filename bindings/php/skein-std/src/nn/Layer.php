<?php
namespace Skein\nn;

use Buffers\{Buffer, Tensor};
use Skein\Expression;
use Skein\train\Rng;

/**
 * A layer that owns its weights: the shortcut over the functions of Skein\nn (conv2d(), batch_norm(), ...), which stay the explicit form. A layer
 * is callable ($y = $layer($x)) and calls those functions with its own values.
 *
 * Its parts are its public properties: a Tensor is a weight (trained), unless bufferNames() lists it (kept, not trained: batch norm's running
 * statistics); a Layer is a child layer, an array of Layers a list of them. The names of the values are the property names joined with dots,
 * as PyTorch's state_dict names them ("conv1.weight", "bn1.running_mean", "blocks.0.ln1.weight"), so a checkpoint PyTorch saved loads into an
 * equivalent model (load()).
 *
 * train() and eval() switch every layer of the tree (dropout, batch norm's statistics). A layer that updates a buffer in training says so with
 * updated(); the Trainer writes the new value after the step.
 */
abstract class Layer
{
    /** training (dropout on, batch norm with the batch's statistics) or not */
    public bool $training = true;
    /** @var array<string, Expression> the buffers' new values computed in this call (training): name => value */
    private array $pending = [];

    /** the names of this layer's own properties that are buffers, not weights */
    protected function bufferNames(): array
    {
        return [];
    }

    /** $this->conv1($x) for ($this->conv1)($x): a child layer called by its property's name */
    public function __call(string $name, array $args): mixed
    {
        $layer = self::publicProperties($this)[$name] ?? null;
        if (!$layer instanceof Layer) throw new \BadMethodCallException(static::class . " has no method or layer '$name'");
        return $layer(...$args);
    }

    /** this layer's children by name: its public Layer properties, and the Layers of its public array properties ("<property>.<index>") */
    public function children(): array
    {
        $c = [];
        foreach (self::publicProperties($this) as $k => $v) {
            if ($v instanceof Layer) $c[$k] = $v;
            elseif (is_array($v)) foreach ($v as $i => $m) if ($m instanceof Layer) $c["$k.$i"] = $m;
        }
        return $c;
    }

    /** @return array<string, Tensor|Expression> the weights of the tree, by their dotted names */
    public function parameters(): array
    {
        return $this->values(false);
    }

    /** @return array<string, Tensor|Expression> the buffers of the tree, by their dotted names */
    public function buffers(): array
    {
        return $this->values(true);
    }

    /** the weights and the buffers: PyTorch's state_dict */
    public function stateDict(): array
    {
        return $this->values(false) + $this->values(true);
    }

    private function values(bool $buffers, string $prefix = ''): array
    {
        $r = [];
        foreach (self::publicProperties($this) as $k => $v)
            if (($v instanceof Tensor || $v instanceof Expression) && in_array($k, $this->bufferNames(), true) === $buffers) $r[$prefix . $k] = $v;
        foreach ($this->children() as $k => $m) $r += $m->values($buffers, "$prefix$k.");
        return $r;
    }

    /** the layer of the tree that owns the value $name, and the property: [Layer, property] */
    private function owner(string $name): array
    {
        $m = $this;
        $parts = explode('.', $name);
        $prop = array_pop($parts);
        while ($parts) {
            $c = $m->children();
            $k = array_shift($parts);
            if (!isset($c[$k]) && $parts && isset($c["$k.$parts[0]"])) $k .= '.' . array_shift($parts);   /* (a list: "<property>.<index>") */
            $m = $c[$k] ?? throw new \OutOfBoundsException("No layer '$k' for '$name'");
        }
        return [$m, $prop];
    }

    /**
     * Sets the weights and buffers from $values (name => Tensor) or from a safetensors file (a PyTorch state_dict saved with safetensors), copied into
     * memory of their own (training writes into them). $strict: every value of the tree given and nothing else, as PyTorch's load_state_dict
     */
    public function load(array|string $values, bool $strict = true): static
    {
        if (is_string($values)) {
            $w = new \Skein\safetensors\Weights($values);
            $values = [];
            foreach ($w->names() as $n) $values[$n] = $w->get($n);
        }
        $have = $this->stateDict();
        if ($strict && ($missing = array_diff_key($have, $values))) throw new \ValueError('load(): no value for ' . implode(', ', array_keys($missing)));
        if ($strict && ($extra = array_diff_key($values, $have))) throw new \ValueError('load(): no place for ' . implode(', ', array_keys($extra)));
        foreach (array_intersect_key($values, $have) as $n => $t) {
            $want = $have[$n]->shape->toArray();
            if ($t->shape->toArray() !== $want) throw new \ValueError("load(): '$n' is [" . implode(', ', $t->shape->toArray()) . '], the layer has [' . implode(', ', $want) . ']');
            [$m, $p] = $this->owner($n);
            $m->$p = Buffer::fromString(\Skein\cast(\Skein\contiguous($t), $have[$n]->dtype)->compute()->buffer->toString())->view($have[$n]->dtype, $want);
        }
        return $this;
    }

    /** training mode for the whole tree (PyTorch's train()) */
    public function train(bool $on = true): static
    {
        $this->training = $on;
        foreach ($this->children() as $m) $m->train($on);
        return $this;
    }

    /** not training, for the whole tree (PyTorch's eval()) */
    public function eval(): static
    {
        return $this->train(false);
    }

    /** a buffer's new value from this call (training): written over the buffer after the step that computed it */
    protected function updated(string $buffer, Expression $value): void
    {
        $this->pending[$buffer] = $value;
    }

    /** the Rng the tree's random numbers come from (its Dropout layers'), null: none; one per model (its seed and offset are the graph's inputs) */
    public function rng(): ?Rng
    {
        $found = null;
        foreach (self::publicProperties($this) as $v) if ($v instanceof Rng) $found = $v;
        foreach ($this->children() as $m) {
            $r = $m->rng();
            if ($r && $found && $r !== $found) throw new \LogicException('The layers of one model draw from one Rng: give every Dropout the same one');
            $found ??= $r;
        }
        return $found;
    }

    /**
     * Runs $f with the tree's values replaced by $values (name => graph Input, the Trainer's) and in the mode $training; returns [$f()'s result, the
     * buffers' new values by name]. The layers have their own values again afterwards.
     */
    public function with(array $values, bool $training, callable $f): array
    {
        $was = [];
        foreach ($values as $n => $v) { [$m, $p] = $this->owner($n); $was[$n] = [$m, $p, $m->$p]; $m->$p = $v; }
        $mode = $this->modes();
        $this->train($training);
        try {
            $r = $f();
            return [$r, $this->collect()];
        } finally {
            foreach ($was as [$m, $p, $v]) $m->$p = $v;
            $this->restore($mode);
        }
    }

    private function collect(string $prefix = ''): array
    {
        $r = [];
        foreach ($this->pending as $k => $v) $r[$prefix . $k] = $v;
        $this->pending = [];
        foreach ($this->children() as $k => $m) $r += $m->collect("$prefix$k.");
        return $r;
    }

    private function modes(): array
    {
        $r = [$this->training];
        foreach ($this->children() as $m) $r[] = $m->modes();
        return $r;
    }

    /** an object's public properties: get_object_vars() called from no class (inside Layer it would also give Layer's protected and private ones) */
    private static function publicProperties(object $o): array
    {
        return \Closure::bind(static fn() => get_object_vars($o), null, null)();
    }

    private function restore(array $mode): void
    {
        $this->training = array_shift($mode);
        foreach (array_values($this->children()) as $i => $m) $m->restore($mode[$i]);
    }
}
