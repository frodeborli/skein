--TEST--
Graph, Input, Parameter and Callback are final, Expression abstract and open (layers extend it); Parameter is not an Input (round 58)
--SKIPIF--
<?php
if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded');
if (getenv('USE_ZEND_ALLOC') === '0') die('skip a fatal error leaves memory behind: not a leak');
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
echo (new ReflectionClass('Skein\Input'))->isFinal() ? 'Input final' : 'Input open', ', ', (new ReflectionClass('Skein\Parameter'))->isFinal() ? 'Parameter final' : 'Parameter open', ', ', (new ReflectionClass('Skein\Graph'))->isFinal() ? 'Graph final' : 'Graph open', ', ', (new ReflectionClass('Skein\Expression'))->isFinal() ? 'Expression final' : 'Expression open', ', ', (new ReflectionClass('Skein\Expression'))->isAbstract() ? 'abstract' : 'concrete', ', ', (new ReflectionClass('Skein\Callback'))->isFinal() ? 'Callback final' : 'Callback open', "\n";
var_dump(new Skein\Parameter(Buffers\Buffer::fromString(pack('g', 1))->view(Buffers\DType::Float32, [1])) instanceof Skein\Input);
var_dump(new Skein\Input('x') instanceof Skein\Expression, new Skein\Input('x') instanceof Buffers\TensorAggregate, new Skein\Input('x') instanceof ArrayAccess);
eval('class G extends Skein\\Graph {}');
--EXPECTF--
Input final, Parameter final, Graph final, Expression open, abstract, Callback final
bool(false)
bool(true)
bool(true)
bool(true)

Fatal error: Class G cannot extend final class Skein\Graph in %s on line %d
