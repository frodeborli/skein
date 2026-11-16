--TEST--
A user class may extend Expression (a layer: it inherits Expression's TensorInterface), but not implement Buffers\TensorInterface itself
--SKIPIF--
<?php
if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded');
if (getenv('USE_ZEND_ALLOC') === '0') die('skip a fatal error leaves memory behind: not a leak');
?>
--FILE--
<?php
class Mine extends Skein\Expression { public function __construct() { parent::__construct(new Skein\Add(new Skein\Input('x'), 1)); } }
var_dump(new Mine() instanceof Buffers\TensorInterface);
eval('abstract class Other implements Buffers\TensorInterface {}');
echo "not reached\n";
--EXPECTF--
bool(true)

Fatal error: Class Other cannot implement interface Buffers\TensorInterface: only internal classes can implement it in %s on line %d
