--TEST--
pjrt: the small ONNX op models (tests/onnx/models/ops) run on XLA and agree with the reference backend, the ones whose operators were opaque before round 38 included (Conv, the pools, Einsum, Atan/Asin/Acos, a Loop with scan outputs), and run there (no plan falls back)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['pjrt'])) die('skip the pjrt plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
$dir = __DIR__ . '/../onnx/models/ops';
$names = json_decode(file_get_contents("$dir/index.json"), true);
$dtypes = ['float32' => DType::Float32, 'float64' => DType::Float64, 'float16' => DType::Float16, 'int64' => DType::Int64, 'int32' => DType::Int32, 'int8' => DType::Int8, 'uint8' => DType::UInt8, 'bool' => DType::Bool];
$pack = ['float32' => 'f', 'float64' => 'd', 'int64' => 'q', 'int32' => 'l', 'int8' => 'c', 'uint8' => 'C', 'bool' => 'C'];
$tensor = fn(array $s) => Buffer::fromString(($b = pack($pack[$s['dtype']] . '*', ...array_map(fn($x) => $s['dtype'] === 'bool' ? (int)$x : $x, $s['data']))) === '' ? "\0" : $b)->view($dtypes[$s['dtype']], $s['shape']);
$flat = function ($t) {
    if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get());
    $j = $t->ndim === 0 ? [$t->value] : $t->jsonSerialize();
    $out = [];
    array_walk_recursive($j, function ($x) use (&$out) { $out[] = is_bool($x) ? (int)$x : $x; });
    return [$t->shape->toArray(), $out];
};
/* the products at matmul precision 'high' (TF32 class: 2^-10 of sum |a b|) */
$cmp = function (array $want, array $got, float $rel, float $abs): ?string {
    if ($got[0] !== $want[0]) return 'shape [' . implode(',', $got[0]) . '] expected [' . implode(',', $want[0]) . ']';
    foreach ($got[1] as $i => $v) {
        $e = $want[1][$i];
        if (is_nan((float)$e) ? !is_nan((float)$v) : (abs($v - $e) > $rel * abs($e) + $abs && !(is_infinite((float)$e) && $v == $e))) return "element $i: $v expected $e";
    }
    return null;
};
$graphs = [];
foreach ($names as $name) {
    $spec = json_decode(file_get_contents("$dir/$name.json"), true);
    if ($spec['opaque']) continue;   // (no mapping: no backend runs it)
    $g = Skein\onnx\load("$dir/$name.onnx");
    $in = [];
    foreach ($spec['inputs'] as $k => $s) if (isset($g->inputs[$k])) $in[$k] = $tensor($s);
    $graphs[$name] = [$g, $in, array_map($flat, (new Skein\Project(backend: 'reference'))->compute($g, $in))];
}
$fail = [];
$dynamic = [];
foreach ($graphs as $name => [$g, $in, $ref]) {
    try {
        $pp = new Skein\Project(backend: 'pjrt', matmulPrecision: 'high');
        $got = array_map($flat, $pp->compute($g, $in));
        foreach ($pp->stats($g)['plans'] as $p) if (!str_starts_with((string)$p['backend'], 'pjrt')) throw new Exception("a plan ran on $p[backend]");
    } catch (Throwable $e) {
        // (round 100: the compat branch's models whose sizes depend on the values of the run: XLA compiles static shapes, the refusal is pjrt's contract)
        if (str_contains($e->getMessage(), 'a dimension whose size depends on the values of the run')) { $dynamic[] = $name; continue; }
        $fail[] = "$name: " . substr($e->getMessage(), 0, 160); continue;
    }
    foreach ($got as $k => $o) {
        $m = 1.0;
        foreach ($ref[$k][1] as $e) if (is_finite((float)$e)) $m = max($m, abs((float)$e));
        if (($err = $cmp($ref[$k], $o, 2e-3, 1e-3 * $m)) !== null) $fail[] = "$name.$k: $err";
    }
}
echo count($graphs), " models: ", count($fail) ? implode("\n", $fail) : 'all agree', "\n";
sort($dynamic);
echo 'refused, sizes that depend on the values: ', implode(', ', $dynamic), "\n";
foreach (['conv', 'conv_group', 'conv1d', 'maxpool', 'averagepool', 'global_pools', 'einsum', 'einsum_more', 'atan', 'asin_acos', 'loop_scan_outputs'] as $n) if (!isset($graphs[$n])) echo "$n: not run\n";
?>
--EXPECT--
177 models: all agree
refused, sizes that depend on the values: conv_dynamic_length, einsum_dynamic, pad_dynamic, pad_dynamic_negative
