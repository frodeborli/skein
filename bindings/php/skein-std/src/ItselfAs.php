<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

/**
 * @internal An expression one of whose named results is the expression itself ($svd->u, AddRmsNorm's ->norm): the class declares the
 * property, names it in ITSELF and unsets it in its constructor, and the property is served by __get. (Round 100) a property holding $this
 * is a reference cycle: the expression, everything it reads and the weights under it (device memory of a loaded model) outlived the last
 * reference until PHP's cycle collector happened to run.
 */
trait ItselfAs
{
    public function __get(string $name): mixed
    {
        if ($name === static::ITSELF) return $this;
        throw new \Error('Undefined property: ' . static::class . '::$' . $name);
    }

    public function __isset(string $name): bool
    {
        return $name === static::ITSELF;
    }
}
