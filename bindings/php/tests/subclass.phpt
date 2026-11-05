--TEST--
Expression, Input and Graph cannot be extended or implemented in PHP code
--SKIPIF--
<?php
if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded');
if (getenv('USE_ZEND_ALLOC') === '0') die('skip a fatal error leaves memory behind: not a leak');
?>
--FILE--
<?php
class Mine extends Skein\Expression {}
echo "not reached\n";
--EXPECTF--
Fatal error: Class Mine cannot implement interface Buffers\TensorInterface: only internal classes can implement it in %s on line %d
