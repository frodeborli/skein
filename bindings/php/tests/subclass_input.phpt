--TEST--
Graph and Parameter are final; Input and Expression are open (Parameter extends Input; layers extend Expression)
--SKIPIF--
<?php
if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded');
if (getenv('USE_ZEND_ALLOC') === '0') die('skip a fatal error leaves memory behind: not a leak');
?>
--FILE--
<?php
echo (new ReflectionClass('Skein\Input'))->isFinal() ? 'Input final' : 'Input open', ', ', (new ReflectionClass('Skein\Parameter'))->isFinal() ? 'Parameter final' : 'Parameter open', ', ', (new ReflectionClass('Skein\Graph'))->isFinal() ? 'Graph final' : 'Graph open', ', ', (new ReflectionClass('Skein\Expression'))->isFinal() ? 'Expression final' : 'Expression open', "\n";
var_dump(new Skein\Input('x') instanceof Skein\Expression, new Skein\Input('x') instanceof Buffers\TensorInterface, new Skein\Input('x') instanceof ArrayAccess);
eval('class G extends Skein\\Graph {}');
--EXPECTF--
Input open, Parameter final, Graph final, Expression open
bool(true)
bool(true)
bool(true)

Fatal error: Class G cannot extend final class Skein\Graph in %s on line %d
