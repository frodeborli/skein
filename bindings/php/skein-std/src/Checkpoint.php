<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

/**
 * Activation checkpointing of a part of a model: $f(array $values): array, the values it returns under the keys of $values, each of the same
 * shape and dtype (a layer: the residual stream in and out). grad() keeps only $values for the backward pass and computes what $f makes from
 * them again there: less memory (a layer's inner values are not kept), about one more forward pass of work. A Scan of one iteration with
 * $checkpoint. The object is the first of the values $f returns.
 */
final class Checkpoint extends Expression
{
    /** @var array<Expression> what $f returned, under the keys of $values (the first: this object) */
    public readonly array $carries;

    public function __construct(callable $f, array $values)
    {
        $scan = new Scan(fn(array $c, callable $row) => [$f($c), []], $values, 1, false, true);
        parent::__construct($scan);
        $this->carries = [array_key_first($values) => $this] + $scan->carries;
    }
}
