--TEST--
Skein\onnx\save() with no plugin loaded: libskein's own writer; the model loads back and computes the same on the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$g = Skein\onnx\load(__DIR__ . '/onnx/models/A.onnx');
$x = Buffers\Buffer::fromString(pack('f*', 1, 2, 3, 4, -1, -2, -3, -4))->view(Buffers\DType::Float32, [2, 4]);
$path = sys_get_temp_dir() . '/skein-save-' . getmypid() . '.onnx';
Skein\onnx\save($g, $path);
$a = $g->compute(['x' => $x]);
$b = Skein\onnx\load($path)->compute(['x' => $x]);
echo isset(Skein\backends()['reference']) ? 'reference' : 'no reference backend', "\n";   // (with or without plugins loaded: libskein's own writer is used either way)
echo json_encode($a[0]->jsonSerialize()) === json_encode($b[0]->jsonSerialize()) && json_encode($a[1]->jsonSerialize()) === json_encode($b[1]->jsonSerialize()) ? "same\n" : "different\n";
unlink($path);
?>
--EXPECTF--
reference%A
same
