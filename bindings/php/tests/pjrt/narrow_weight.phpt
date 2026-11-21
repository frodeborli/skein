--TEST--
pjrt: a Float32 product with a Float16 or BFloat16 weight widened to Float32 (a model holding its weights narrow and computing in Float32, round 83) is one dot_general of the narrow weight as it is and the activation rounded to its dtype, accumulated in Float32 (XLA never widens the weight), where the product's precision allows that rounding (Float16: high, BFloat16: medium); under 'highest' it stays a Float32 product. Each equals the reference backend within its precision
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute};

$K = 256; $N = 128;
$f32 = fn(array $s, callable $f) => Buffer::fromString(pack('g*', ...array_map($f, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$one = fn($r) => is_array($r) ? reset($r) : $r;
$flat = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); $o = []; $j = $t->jsonSerialize(); array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$w = $f32([$N, $K], fn($i) => sin($i * 0.37) * 0.05);
$dir = sys_get_temp_dir() . '/skein-narrow-' . getmypid();
foreach ([['f16', DType::Float16, 'high', 'xf16'], ['f16', DType::Float16, 'highest', 'xf32'], ['bf16', DType::BFloat16, 'medium', 'xbf16'], ['bf16', DType::BFloat16, 'high', 'xf32']] as [$dt, $type, $prec, $operands]) {
    $narrow = $one((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($w, $type)]), []));
    $x = new Input('x', DType::Float32, [4, $K]);
    $xs = ['x' => $f32([4, $K], fn($i) => cos($i * 0.1 + $K))];
    $g = new Graph(['y' => new MatMul($x, new Permute(new Cast($narrow, DType::Float32), [1, 0]))]);
    $want = $flat($one((new Project(backend: 'reference'))->compute($g, $xs)));
    @mkdir($dir); array_map('unlink', glob("$dir/*"));
    putenv("SKEIN_PJRT_DUMP_DIR=$dir");
    $got = $flat($one((new Project(backend: 'pjrt', matmulPrecision: $prec))->compute($g, $xs)));
    putenv('SKEIN_PJRT_DUMP_DIR');
    $text = implode("\n", array_map('file_get_contents', glob("$dir/*.mlir")));
    preg_match_all('/stablehlo\.dot_general .*: \(tensor<\d+x\d+(x[a-z0-9]+)>, tensor<\d+x\d+(x[a-z0-9]+)>\) -> tensor<\d+x\d+xf32>/', $text, $m, PREG_SET_ORDER);
    $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
    $tol = ($operands === 'xf32' ? 1e-5 : ($dt === 'f16' ? 2e-3 : 1e-2)) * 0.05 * $K;
    printf("%s at %s: %s, %s\n", $dt, $prec, $m ? 'a dot of ' . $m[0][1] . ' and ' . $m[0][2] . ', Float32 result' : 'no dot found', $d <= $tol ? 'agrees' : "differs by $d");
}
array_map('unlink', glob("$dir/*")); @rmdir($dir);
?>
--EXPECT--
f16 at high: a dot of xf16 and xf16, Float32 result, agrees
f16 at highest: a dot of xf32 and xf32, Float32 result, agrees
bf16 at medium: a dot of xbf16 and xbf16, Float32 result, agrees
bf16 at high: a dot of xf32 and xf32, Float32 result, agrees
