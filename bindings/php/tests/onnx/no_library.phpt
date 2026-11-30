--TEST--
ONNX without ONNX Runtime: libskein imports a model (Expressions), the reference backend runs it, libskein's writer saves it and the saved model loads back and computes the same; the onnxruntime backend is gone (round 37)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input};
try { new Skein\Project(backend: 'onnxruntime'); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
var_dump(function_exists('Skein\\onnx\\available'), class_exists('Skein\\onnx\\CudaDevice'));
$g = Skein\onnx\load(__DIR__ . '/models/A.onnx');
$x = Buffers\Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(Buffers\DType::Float32, [1, 4]);
$ref = (new Skein\Project(backend: 'reference'))->compute($g, ['x' => $x])[1]->jsonSerialize();   // (the default project's device rounds its way: within 1e-5, the reference's printed)
$near = fn($a) => array_map(fn($v, $w) => abs($v - $w) <= 1e-5 * abs($w) ? $w : $v, $a, $ref);
echo json_encode($near($g->compute(['x' => $x])[1]->jsonSerialize())), "\n";
echo (new Skein\Project(backend: 'reference'))->compute(new Skein\Graph(['s' => $g->outputs['s']]), ['x' => $x])[0]->dtype->name, "\n";
$path = sys_get_temp_dir() . '/skein-nolib-' . getmypid() . '.onnx';
Skein\onnx\save($g, $path);
echo json_encode($near(Skein\onnx\load($path)->compute(['x' => $x])[1]->jsonSerialize())), "\n";
unlink($path);
--EXPECTF--
ValueError: new Project(): no backend 'onnxruntime' (%s)
bool(false)
bool(false)
[7.856132507324219]
Float32
[7.856132507324219]
