--TEST--
pjrt: attention and its gradients (attention_grad, what grad() writes) as XLA's cuDNN fused attention, forward and backward, for Float16 and BFloat16 (causal or no mask, head sizes up to 128): within attention's tolerance of the reference backend; Float32 runs as the decomposition (cuDNN has no Float32 fused attention)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\{Attention, Cast, Mul, Sum};
mt_srand(2);
foreach ([[DType::BFloat16, 8e-3], [DType::Float16, 4e-3], [DType::Float32, 1e-5]] as [$dt, $tol]) {
    foreach ([[true, 128, 64], [false, 96, 32]] as [$causal, $t, $d]) {
        $mk = fn($s) => (new Cast(gfd_rand($s, 1.0), $dt))->compute();
        $v = ['q' => $mk([1, 4, $t, $d]), 'k' => $mk([1, 2, $t, $d]), 'v' => $mk([1, 2, $t, $d])];
        $i = [];
        foreach ($v as $k => $x) $i[$k] = new Input($k, $dt, $x->shape->toArray());
        $o = new Attention($i['q'], $i['k'], $i['v'], null, null, $causal);
        $loss = new Sum(new Mul(new Cast($o, DType::Float32), (new Cast(gfd_rand([1, 4, $t, $d]), DType::Float32))->compute()));
        $g = new Graph(['o' => $o] + Skein\grad($loss, $i));
        $want = array_map('gfd_flat', (new Skein\Project(backend: 'reference'))->compute($g, $v));
        $label = sprintf('%s %s T=%d D=%d', $dt->name, $causal ? 'causal' : 'no mask', $t, $d);
        try {
            $got = array_map(fn($x) => gfd_flat($x->to(Buffers\CpuDevice::get())), (new Skein\Project(backend: 'pjrt', options: ['require_kernels' => true]))->compute($g, $v));
        } catch (Throwable $e) {
            echo "$label: ", preg_replace('/^.*?(attention[^:]*: )/', '$1', $e->getMessage()), "\n";
            continue;
        }
        $worst = 0.0;
        foreach ($want as $j => $w) { $sc = \max(array_map('abs', $w)); foreach ($w as $e => $x) $worst = \max($worst, \abs($x - $got[$j][$e]) / $sc); }
        echo "$label: the fused attention, ", $worst <= $tol ? 'within' : "off by $worst over", " $tol of the largest\n";
    }
}
?>
--EXPECTF--
BFloat16 causal T=128 D=64: the fused attention, within 0.008 of the largest
BFloat16 no mask T=96 D=32: the fused attention, within 0.008 of the largest
Float16 causal T=128 D=64: the fused attention, within 0.004 of the largest
Float16 no mask T=96 D=32: the fused attention, within 0.004 of the largest
Float32 causal T=128 D=64: %sattention%sFloat16 and BFloat16 only%s
Float32 no mask T=96 D=32: %sattention%sFloat16 and BFloat16 only%s
