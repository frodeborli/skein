--TEST--
import: small models (one operator each, composites, opaque nodes, every way to store weights) agree with Python ONNX Runtime's outputs (stored with the models) on the reference backend; models whose operators have no mapping are opaque, which no backend runs (onnx_ops.phpt in tests/ggml: the same models on ggml); the names of those are listed
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\Graph;

$dir = __DIR__ . '/models/ops';
$names = json_decode(file_get_contents("$dir/index.json"), true);
$dtypes = ['float32' => DType::Float32, 'float64' => DType::Float64, 'float16' => DType::Float16, 'int64' => DType::Int64, 'int32' => DType::Int32, 'int8' => DType::Int8, 'uint8' => DType::UInt8, 'bool' => DType::Bool];
$pack = ['float32' => 'f', 'float64' => 'd', 'int64' => 'q', 'int32' => 'l', 'int8' => 'c', 'uint8' => 'C', 'bool' => 'C'];

function tensorOf(array $spec, array $dtypes, array $pack): Buffers\Tensor
{
    $d = $spec['data'];
    $bin = pack($pack[$spec['dtype']] . '*', ...array_map(fn($x) => $spec['dtype'] === 'bool' ? (int)$x : $x, $d));
    return Buffer::fromString($bin === '' ? "\0" : $bin)->view($dtypes[$spec['dtype']], $spec['shape']);
}

function flat(Buffers\Tensor $t): array
{
    $j = $t->ndim === 0 ? [$t->value] : $t->jsonSerialize();
    $out = [];
    array_walk_recursive($j, function ($x) use (&$out) { $out[] = is_bool($x) ? (int)$x : $x; });
    return $out;
}

function compare(array $spec, Buffers\Tensor $got): ?string
{
    if ($got->shape->toArray() !== $spec['shape']) return 'shape [' . implode(',', $got->shape->toArray()) . '] expected [' . implode(',', $spec['shape']) . ']';
    $f = flat($got);
    if (count($f) !== count($spec['data'])) return 'size';
    foreach ($f as $i => $v) {
        $e = $spec['data'][$i];
        if (is_nan((float)$e) ? !is_nan((float)$v) : (abs($v - $e) > 1e-4 * abs($e) + 2e-5 && !(is_infinite((float)$e) && $v == $e))) return "element $i: $v expected $e";
    }
    return null;
}

$fail = [];
$ran = 0;
$opaque = [];
foreach ($names as $name) {
    $spec = json_decode(file_get_contents("$dir/$name.json"), true);
    $g = Skein\onnx\load("$dir/$name.onnx");
    $in = [];
    foreach ($spec['inputs'] as $k => $s) {
        if (isset($g->inputs[$k])) $in[$k] = tensorOf($s, $dtypes, $pack);
    }
    try {
        $got = (new Skein\Project(backend: 'reference'))->compute($g, $in);
    } catch (Throwable $e) {
        if ($spec['opaque']) { $opaque[] = $name; continue; }   // no mapping
        $fail[] = "$name: " . get_class($e) . ': ' . substr($e->getMessage(), 0, 200);
        continue;
    }
    if ($spec['opaque']) { $fail[] = "$name: the reference backend ran an opaque node"; continue; }
    $ran++;
    $k = 0;
    foreach ($spec['outputs'] as $oname => $o) {
        $err = compare($o, $got[$k++]);
        if ($err !== null) $fail[] = "$name.$oname: $err";
    }
}
echo count($names), " models: the reference backend ran $ran; opaque: ", implode(', ', $opaque), "\n";
echo count($fail) ? implode("\n", $fail) : 'all outputs agree with Python onnxruntime', "\n";
--EXPECT--
157 models: the reference backend ran 156; opaque: opaque_det
all outputs agree with Python onnxruntime
