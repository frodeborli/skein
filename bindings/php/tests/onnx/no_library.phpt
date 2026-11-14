--TEST--
ONNX without ONNX Runtime: libskein imports a model (Expressions), the reference backend runs it, libskein's writer saves it and the saved model loads back and computes the same; the onnxruntime backend is gone (round 37)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php
use Buffers\DType;
use Skein\{Graph, Input};
try { (new Graph(['y' => Skein\neg(new Input('x', DType::Float32, [2]))]))->withBackend('onnxruntime'); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
var_dump(function_exists('Skein\\onnx\\available'), class_exists('Skein\\onnx\\CudaDevice'));
$g = Skein\onnx\load(__DIR__ . '/models/A.onnx');
$x = Buffers\Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(Buffers\DType::Float32, [1, 4]);
echo json_encode($g->compute(['x' => $x])[1]->jsonSerialize()), "\n";
echo (new Skein\Graph(['s' => $g->outputs['s']]))->withBackend('reference')->compute(['x' => $x])[0]->dtype->name, "\n";
$path = sys_get_temp_dir() . '/skein-nolib-' . getmypid() . '.onnx';
Skein\onnx\save($g, $path);
echo json_encode(Skein\onnx\load($path)->compute(['x' => $x])[1]->jsonSerialize()), "\n";
unlink($path);
--EXPECT--
ValueError: Unknown backend 'onnxruntime'
bool(false)
bool(false)
[7.856132507324219]
Float32
[7.856132507324219]
