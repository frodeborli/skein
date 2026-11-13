--TEST--
import: small models (one operator each, composites, opaque nodes, every way to store weights) agree with Python ONNX Runtime on both backends
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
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
$ran = ['reference' => 0, 'onnxruntime' => 0];
$onlyOrt = 0;
foreach ($names as $name) {
    $spec = json_decode(file_get_contents("$dir/$name.json"), true);
    $g = Skein\onnx\load("$dir/$name.onnx");
    $in = [];
    foreach ($spec['inputs'] as $k => $s) {
        if (isset($g->inputs[$k])) $in[$k] = tensorOf($s, $dtypes, $pack);
    }
    foreach (['reference', 'onnxruntime'] as $backend) {
        if ($backend === 'onnxruntime' && !Skein\onnx\available()) continue;
        try {
            $got = $g->withBackend($backend)->compute($in);
        } catch (Throwable $e) {
            if ($backend === 'reference' && $spec['opaque']) { $onlyOrt++; continue; }   // no primitive: onnxruntime only
            $fail[] = "$name on $backend: " . get_class($e) . ': ' . substr($e->getMessage(), 0, 200);
            continue;
        }
        if ($backend === 'reference' && $spec['opaque']) { $fail[] = "$name: the reference backend ran an opaque node"; continue; }
        $ran[$backend]++;
        $k = 0;
        foreach ($spec['outputs'] as $oname => $o) {
            $err = compare($o, $got[$k++]);
            if ($err !== null) $fail[] = "$name.$oname on $backend: $err";
        }
    }
}
echo count($names), " models: reference ran {$ran['reference']}, onnxruntime ran {$ran['onnxruntime']}, opaque nodes refused by the reference backend $onlyOrt\n";
echo count($fail) ? implode("\n", $fail) : 'all outputs agree with Python onnxruntime', "\n";
--EXPECT--
141 models: reference ran 138, onnxruntime ran 141, opaque nodes refused by the reference backend 3
all outputs agree with Python onnxruntime
