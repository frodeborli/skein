--TEST--
A user class may extend Expression (a layer: it is a Buffers\TensorAggregate) and add methods; every public method of Expression is final
--SKIPIF--
<?php
if (!extension_loaded('skein')) die('skip skein extension not loaded');
if (getenv('USE_ZEND_ALLOC') === '0') die('skip a fatal error leaves memory behind: not a leak');
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
class Mine extends Skein\Expression {
    public function __construct() { parent::__construct(new Skein\Add(new Skein\Input('x'), 1)); }
    public function twice(): Skein\Expression { return $this * 2; }
}
$m = new Mine();
var_dump($m instanceof Buffers\TensorAggregate, $m->twice() instanceof Skein\Mul);
$final = [];
foreach ((new ReflectionClass(Skein\Expression::class))->getMethods(ReflectionMethod::IS_PUBLIC) as $f) if (!$f->isFinal()) $final[] = $f->name;
echo 'public methods that are not final: ', $final ? implode(', ', $final) : 'none', "\n";
eval('class Other extends Skein\Expression { public function compute(array $inputs = []): Buffers\Tensor { return parent::compute($inputs); } }');
echo "not reached\n";
--EXPECTF--
bool(true)
bool(true)
public methods that are not final: none

Fatal error: Cannot override final method Skein\Expression::compute() in %s on line %d
