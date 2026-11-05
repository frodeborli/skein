--TEST--
iree on Vulkan: x * 0 and 0 / x with a constant 0 keep signed zeros, infinities and NaN (the modules declare SignedZeroInfNanPreserve), as the reference backend
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_device('vulkan'); ?>
--INI--
skein.iree_cache_dir=/tmp/skein-iree-phpt-sz
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use function Skein\{mul, div, full, arange};

$dev = null;
foreach (Skein\iree\devices() as $d) if ($d['kind'] === 'vulkan' && !str_contains($d['label'], 'llvmpipe')) { $dev = $d['name']; break; }
function show($t): string { return implode(' ', array_map(fn($v) => is_float($v) ? (is_nan($v) ? 'NAN' : ($v == 0 && fdiv(1, $v) < 0 ? '-0' : (string)$v)) : (string)$v, unpack(match ($t->dtype) { DType::Float32 => 'g*', DType::Float64 => 'e*', default => 'l*' }, Skein\contiguous(host($t))->compute()->buffer->toString()))); }

$x = new Input('x', DType::Float32, [3]);
$cases = [
    'mul(full([], 0.0), x)' => [new Graph(['y' => mul(full([], 0.0, DType::Float32), $x)]), ['x' => f32([INF, -0.0, 1.0], [3])]],
    'div(full(0, i32), arange(-3, 5, 3))' => [new Graph(['y' => div(full([], 0, DType::Int32), arange(-3, 5, 3, DType::Int32))]), []],
];
foreach ($cases as $name => [$g, $in]) {
    $ref = show($g->withBackend('reference')->compute($in)[0]);
    $got = show($g->withBackend('iree', ['target' => $dev])->compute($in)[0]);
    echo "$name: $ref", $got === $ref ? '' : "  vulkan: $got", "\n";
}
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/skein-iree-phpt-sz/*')); @rmdir('/tmp/skein-iree-phpt-sz'); ?>
--EXPECT--
mul(full([], 0.0), x): NAN -0 0
div(full(0, i32), arange(-3, 5, 3)): -0 NAN 0
