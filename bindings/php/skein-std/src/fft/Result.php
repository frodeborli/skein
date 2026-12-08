<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Skein\{Complex, Expression};

/**
 * @internal A transform's result (widen round 15): of a complex input the object is the complex result, else its real part (as before complex
 * dtypes); ->real, ->imag and ->complex name the parts and the whole either way. (The property that is the object itself is served by __get:
 * a property holding $this is a reference cycle, \Skein\ItselfAs)
 */
trait Result
{
    /** the real part (the object itself unless the input was complex) */
    public readonly Expression $real;
    /** the imaginary part */
    public readonly Expression $imag;
    /** the result as one complex tensor (Float32 parts: Complex64; the object itself when the input was complex) */
    public readonly Expression $complex;

    /** whether the object is the complex result (its input was complex) */
    private bool $isComplex = false;

    public function __get(string $name): mixed
    {
        if ($name === ($this->isComplex ? 'complex' : 'real')) return $this;
        throw new \Error('Undefined property: ' . static::class . '::$' . $name);
    }

    public function __isset(string $name): bool
    {
        return $name === 'real' || $name === 'complex';
    }

    private function result(Expression $re, Expression $im, bool $complex): void
    {
        $this->isComplex = $complex;
        if ($complex) {
            parent::__construct(new Complex($re, $im));
            unset($this->complex);
            $this->real = $re;
        } else {
            parent::__construct($re);
            unset($this->real);
            $this->complex = new Complex($re, $im);
        }
        $this->imag = $im;
    }
}
