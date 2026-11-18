--TEST--
Skein\copy_into(): host to device, device to device and device to host into tensors that exist (skein-std's Generator copies a speculative round's next tokens on the device this way); another shape is a ValueError. Regression: a backend copied a smaller tensor into a larger one
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
$dev = new Skein\ggml\Device(Skein\backends()['ggml'][0]);
$a = Buffer::fromString(pack('q*', 1, 2, 3, 4))->view(DType::Int64, [4]);
$d1 = (new Buffer(32))->view(DType::Int64, [4])->to($dev);
$d2 = (new Buffer(32))->view(DType::Int64, [4])->to($dev);
Skein\copy_into($d1, $a);
Skein\copy_into($d2, $d1);
$h = new Buffer(32); $hv = $h->view(DType::Int64, [4]);
Skein\copy_into($hv, $d2);
echo json_encode($hv->jsonSerialize()), ' ', json_encode($d2->to(CpuDevice::get())->jsonSerialize()), "\n";
try { Skein\copy_into($d1, Buffer::fromString(pack('q*', 1, 2))->view(DType::Int64, [2])); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), "\n"; }
?>
--EXPECT--
[1,2,3,4] [1,2,3,4]
ValueError
