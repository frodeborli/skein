--TEST--
ggml: the small ONNX op models (tests/onnx/models/ops, one operator each and composites) run on every ggml device and agree with the reference backend: integer division and remainder, flip, prod, Bool and Int8/UInt8 inputs, outputs and constants, take along any axis with negative indices, slices with negative steps, values of 5 dimensions whose two outermost are not told apart, topk of several rows and of the smallest, products whose batch dimensions both broadcast
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Take;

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
/* within 1e-4 (ggml-cpu); on the GPUs the products at matmul precision 'high' (TF32 class: 2^-10 of sum |a b|, here up to about 1) */
$cmp = function (array $want, array $got, float $rel, float $abs): ?string {
    if ($got[0] !== $want[0]) return 'shape [' . implode(',', $got[0]) . '] expected [' . implode(',', $want[0]) . ']';
    foreach ($got[1] as $i => $v) {
        $e = $want[1][$i];
        if (is_nan((float)$e) ? !is_nan((float)$v) : (abs($v - $e) > $rel * abs($e) + $abs && !(is_infinite((float)$e) && $v == $e))) return "element $i: $v expected $e";
    }
    return null;
};
$devices = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc')));
$graphs = [];
foreach ($names as $name) {
    $spec = json_decode(file_get_contents("$dir/$name.json"), true);
    if ($spec['opaque']) continue;   // (no mapping: no backend runs it)
    if ($name === 'conv_dynamic_length' || $name === 'pad_dynamic' || $name === 'einsum_dynamic' || $name === 'scatter_nd_empty' || $name === 'norm_dynamic_length' || $name === 'pad_dynamic_negative') continue;   // (a length of unknown size: ggml needs every dimension known, docs/design/compat-survey.md)
    $g = Skein\onnx\load("$dir/$name.onnx");
    $in = [];
    foreach ($spec['inputs'] as $k => $s) if (isset($g->inputs[$k])) $in[$k] = $tensor($s);
    $graphs[$name] = [$g, $in, array_map($flat, (new Skein\Project(backend: 'reference'))->compute($g, $in))];
}
foreach ($devices as $dev) {
    $cpu = str_contains($dev, 'cpu');
    $fail = [];
    foreach ($graphs as $name => [$g, $in, $ref]) {
        try {
            $gp = new Skein\Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: $cpu ? null : 'high');
            $got = array_map($flat, $gp->compute($g, $in));
        } catch (Throwable $e) { $fail[] = "$name: " . substr($e->getMessage(), 0, 160); continue; }
        /* (a GPU's Float32 products at precision 'high': about 2^-10 of the sum of |terms|, which the largest result bounds from below: the absolute
         * tolerance scales with it; a convolution sums many terms) */
        foreach ($got as $k => $o) {
            $m = 1.0;
            foreach ($ref[$k][1] as $e) if (is_finite((float)$e)) $m = max($m, abs((float)$e));
            if (($err = $cmp($ref[$k], $o, $cpu ? 1e-4 : 2e-3, $cpu ? 2e-5 : 1e-3 * $m)) !== null) $fail[] = "$name.$k: $err";
        }
    }
    echo $cpu ? "$dev: " . count($graphs) . " models, " . (count($fail) ? implode("\n", $fail) : 'all agree') . "\n" : (count($fail) ? "$dev: " . implode("\n", $fail) . "\n" : '');
}
// a negative index along the first axis counts from the end (get_rows read out of bounds: an abort on ggml-cpu)
$x = Buffer::fromString(pack('g*', ...range(1, 12)))->view(DType::Float32, [4, 3]);
$i = Buffer::fromString(pack('q*', -1, 0, -4))->view(DType::Int64, [3]);
foreach ($devices as $dev) {
    $o = (new Skein\Project(backend: 'ggml', options: ['device' => $dev]))->compute((new Skein\Graph(['y' => new Take($x, $i, 0)])), []);
    $r = $flat(is_array($o) ? reset($o) : $o);
    if ($r[1] !== [10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]) echo "$dev: take with negative indices: ", json_encode($r[1]), "\n";
}
echo "done\n";
--EXPECT--
ggml-cpu:0: 171 models, all agree
done
