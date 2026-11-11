--TEST--
pjrt: a read-only captured tensor is uploaded once, but found again by its contents too, not by its address alone (regression, round 24: memory is reused, and a freed table of a decomposition, rope's frequencies of another theta, was found at a new table's address: the named_ops flake)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
$buf = Buffer::fromString(pack('g*', 1, 2, 3, 4));
$w = $buf->view(DType::Float32, [4]);
$r = $buf->readOnly()->view(DType::Float32, [4]);   /* the same memory, read-only: what the backend uploads once */
$x = new Input('x', DType::Float32, [4]);
$g = (new Graph(['y' => $x * $r]))->withBackend('pjrt');
$one = Buffer::fromString(pack('g*', 1, 1, 1, 1))->view(DType::Float32, [4]);
echo json_encode($g->compute(['x' => $one])[0]->to(Buffers\CpuDevice::get())->toArray()), "\n";
(new Graph(['v' => $x * 10.0]))->withBackend('reference')->computeInto(['v' => $w], ['x' => $one]);   /* other values at the same address (as a new tensor there) */
echo json_encode($g->compute(['x' => $one])[0]->to(Buffers\CpuDevice::get())->toArray()), "\n";
?>
--EXPECT--
[1,2,3,4]
[10,10,10,10]
