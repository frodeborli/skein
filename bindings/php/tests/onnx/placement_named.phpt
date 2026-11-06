--TEST--
placement: each stage runs the named operations its backend claims as kernels and the others as their decompositions (onnxruntime claims rms_norm, the reference backend claims nothing); the result equals the reference backend's; the plan says how each ran
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{rms_norm, softplus, silu, mul, add};

$x = new Input('x', DType::Float32, [2, 8]);
$w = Buffer::fromString(pack('g*', ...array_map(fn($i) => 0.5 + $i / 16, range(0, 7))))->view(DType::Float32, [8]);
$h = rms_norm($x, $w, 1e-6);
$y = rms_norm(add(softplus($h), silu($h)), $w, 1e-6, true);
$g = new Graph(['y' => $y]);
$in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 3, range(1, 16))))->view(DType::Float32, [2, 8])];
$want = $g->withBackend('reference')->compute($in)[0]->jsonSerialize();
$p = $g->withBackend('onnxruntime', ['devices' => ['onnxruntime:cpu' => '4G', 'reference:cpu' => '4G'], 'pins' => ['rms_norm' => 'onnxruntime:cpu', 'softplus' => 'reference:cpu', 'silu' => 'reference:cpu']]);
$got = $p->compute($in)[0]->jsonSerialize();
$d = 0.0;
foreach ($want as $r => $row) foreach ($row as $c => $v) $d = max($d, abs($v - $got[$r][$c]) / max(1, abs($v)));
echo $d < 1e-5 ? 'equal' : "DIFFERENT $d", "\n";
$p->compute($in);
foreach ($p->placement($in)['ran'] as $s) echo $s['target'], ': ', implode(', ', $s['named']), "\n";
// require_kernels: the stage of the reference backend would decompose
try { $g->withBackend('onnxruntime', ['devices' => ['onnxruntime:cpu' => '4G', 'reference:cpu' => '4G'], 'pins' => ['softplus' => 'reference:cpu'], 'require_kernels' => true])->compute($in); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECT--
equal
onnxruntime:cpu: rms_norm: kernel
reference:cpu: softplus: decomposed (the backend claims no operations), silu: decomposed (the backend claims no operations)
onnxruntime:cpu: rms_norm: kernel
ValueError: require_kernels: rms_norm in stage 0 would be decomposed on reference:cpu: the backend claims no operations
