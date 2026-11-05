--TEST--
without the ONNX Runtime library the extension loads, imports, saves and runs models on the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--INI--
skein.onnxruntime_library=/nonexistent/libonnxruntime.so
--FILE--
<?php
use Buffers\DType;
use Skein\{Graph, Input};
var_dump(Skein\onnx\available());
echo implode(',', array_keys(Skein\backends())), "\n";
echo isset(Skein\onnx\info()['error']) ? "error: " . Skein\onnx\info()['error'] : 'loaded', "\n";
foreach ([fn() => Skein\onnx\load('/nonexistent.onnx', ['cpu'], ['import' => false])] as $f) {
    try { $f(); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
try { (new Graph(['y' => Skein\neg(new Input('x', DType::Float32, [2]))]))->withBackend('onnxruntime'); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
// the importer does not need the library: the model is Expressions, and the reference backend runs them
$g = Skein\onnx\load(__DIR__ . '/models/A.onnx');
$x = Buffers\Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(Buffers\DType::Float32, [1, 4]);
echo json_encode($g->compute(['x' => $x])[1]->jsonSerialize()), "\n";
echo (new Skein\Graph(['s' => $g->outputs['s']]))->withBackend('reference')->compute(['x' => $x])[0]->dtype->name, "\n";
// saving is libskein's writer: no library needed either; the saved model loads back and computes the same
$path = sys_get_temp_dir() . '/skein-nolib-' . getmypid() . '.onnx';
Skein\onnx\save($g, $path);
echo json_encode(Skein\onnx\load($path)->compute(['x' => $x])[1]->jsonSerialize()), "\n";
unlink($path);
--EXPECT--
bool(false)
reference
error: ONNX Runtime not found; the library is '/nonexistent/libonnxruntime.so' and dlopen says: /nonexistent/libonnxruntime.so: cannot open shared object file: No such file or directory
RuntimeException: ONNX Runtime not found; the library is '/nonexistent/libonnxruntime.so' and dlopen says: /nonexistent/libonnxruntime.so: cannot open shared object file: No such file or directory
ValueError: Unknown backend 'onnxruntime'
[7.856132507324219]
Float32
[7.856132507324219]
