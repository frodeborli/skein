--TEST--
ggml-cuda (compiler 4): erf and gelu of BFloat16, Float16 and Float32 operands of odd sizes (35, 3, 129 elements: no multiple of four), the
result and the gradient, against the reference. The plugin's erf kernel was given the VisOp of its operand's conversion to Float32
(f32() of a BFloat16 operand pushed its own, and vis_ops.back() was that one): diffops' erf of a BFloat16 [5, 7] gave -1.84 for 0.96, 34
of 35 values wrong
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Cast, Erf, Gelu, Graph, Input, Mul, Project, Sum};
mt_srand(3);
$bad = [];
foreach ([[5, 7], [3], [1, 129]] as $shape) foreach ([DType::BFloat16, DType::Float16, DType::Float32] as $dt) foreach (['erf', 'gelu'] as $op) {
    $v = ['x' => (new Cast(gfd_rand($shape, 2.0), DType::Float32))->compute(), 'r' => (new Cast(gfd_rand($shape, 1.0), DType::Float32))->compute()];
    $x = new Input('x', DType::Float32, $shape); $r = new Input('r', DType::Float32, $shape);
    $xn = new Cast($x, $dt);
    $y = $op === 'erf' ? new Erf($xn) : new Gelu($xn);
    $loss = new Sum(new Mul(new Cast($y, DType::Float32), $r));
    $g = new Graph(['y' => new Cast($y, DType::Float32)] + Skein\grad($loss, ['x' => $x]));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute($g, $v));
    $tol = $dt === DType::Float32 ? 1e-5 : ($dt === DType::Float16 ? 4e-3 : 3e-2);
    foreach ($want as $k => $wv) {
        $diff = 0.0; foreach ($wv as $e => $z) $diff = max($diff, abs($z - $got[$k][$e]));
        if ($diff > $tol * max(1.0, max(array_map('abs', $wv)))) $bad[] = sprintf('%s %s %s %s: %.4g off', $op, $dt->name, json_encode($shape), $k, $diff);
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "erf and gelu, 3 dtypes, 3 odd sizes: results and gradients as the reference's\n";
?>
--EXPECT--
erf and gelu, 3 dtypes, 3 odd sizes: results and gradients as the reference's
