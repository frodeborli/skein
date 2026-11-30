--TEST--
export -> import: every small model of import_ops, imported, written by libskein's ONNX writer (Skein\onnx\save()) and as a model directory (Skein\save(): safetensors and the graph in config.json) and read again, gives Python ONNX Runtime's results on the reference backend (named operations without an ONNX operator of their own are written as their decompositions; no operator of a custom skein domain)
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

$rm = function ($p) use (&$rm) { if (is_dir($p)) { foreach (glob("$p/*") as $f) $rm($f); rmdir($p); } elseif (file_exists($p)) unlink($p); };
foreach (['onnx', 'model'] as $how) {
$fail = [];
$ran = ['reference' => 0];
$onlyOrt = 0;
foreach ($names as $name) {
    $spec = json_decode(file_get_contents("$dir/$name.json"), true);
    $f = sys_get_temp_dir() . '/skein-roundtrip-' . getmypid() . '.onnx';
    try {
        if ($how === 'onnx') { Skein\onnx\save(Skein\onnx\load("$dir/$name.onnx"), $f); $g = Skein\onnx\load($f); }
        else { Skein\save(Skein\onnx\load("$dir/$name.onnx"), "$f.d"); $g = Skein\load("$f.d"); }   // a model directory: safetensors and config.json
    } catch (Throwable $e) {
        if ($spec['opaque']) { $onlyOrt++; continue; }   // an opaque node is written as the ONNX node it carries; the reference backend cannot run it either way
        $fail[] = "$name: export or import: " . get_class($e) . ': ' . substr($e->getMessage(), 0, 200);
        continue;
    } finally { $rm($f); $rm("$f.data"); $rm("$f.d"); }
    $in = [];
    foreach ($spec['inputs'] as $k => $s) {
        if (isset($g->inputs[$k])) $in[$k] = tensorOf($s, $dtypes, $pack);
    }
    foreach (['reference'] as $backend) {
        try {
            $got = (new Skein\Project(backend: $backend))->compute($g, $in);
        } catch (Throwable $e) {
            if ($backend === 'reference' && $spec['opaque']) { $onlyOrt++; continue; }   // no mapping: no backend runs it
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
echo $how, ': ', count($names), " models written and read again: the reference backend ran {$ran['reference']}, opaque nodes left out $onlyOrt\n";
echo count($fail) ? implode("\n", $fail) : 'all outputs agree with Python onnxruntime', "\n";
}
?>
--EXPECT--
onnx: 177 models written and read again: the reference backend ran 176, opaque nodes left out 1
all outputs agree with Python onnxruntime
model: 177 models written and read again: the reference backend ran 176, opaque nodes left out 1
all outputs agree with Python onnxruntime
