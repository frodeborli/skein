--TEST--
Skein\onnx\save() with no plugin loaded: libskein's own writer; the model loads back and computes the same on the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); if (isset(Skein\backends()['onnxruntime'])) die('skip the onnxruntime plugin is loaded'); ?>
--FILE--
<?php
$g = Skein\onnx\load(__DIR__ . '/onnx/models/A.onnx');
$x = Buffers\Buffer::fromString(pack('f*', 1, 2, 3, 4, -1, -2, -3, -4))->view(Buffers\DType::Float32, [2, 4]);
$path = sys_get_temp_dir() . '/skein-save-' . getmypid() . '.onnx';
Skein\onnx\save($g, $path);
$a = $g->compute(['x' => $x]);
$b = Skein\onnx\load($path)->compute(['x' => $x]);
echo implode(',', array_keys(Skein\backends())), "\n";
echo json_encode($a[0]->jsonSerialize()) === json_encode($b[0]->jsonSerialize()) && json_encode($a[1]->jsonSerialize()) === json_encode($b[1]->jsonSerialize()) ? "same\n" : "different\n";
unlink($path);
?>
--EXPECTF--
reference%A
same
