--TEST--
ggml: silu(a) * b, which the plugin fuses into one kernel (ggml's GLU), equals the reference backend within silu's contract
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/../named_ops.inc';
use Buffers\DType;
use Skein\{Graph, Input};
foreach (Skein\backends()['ggml'] as $name) {
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['a' => nop_rand([3, 64], 4, $dt), 'b' => nop_rand([3, 64], 2, $dt)];
        $I = ['a' => new Input('a', $dt, [3, 64]), 'b' => new Input('b', $dt, [3, 64])];
        $g = new Graph(['y' => Skein\silu($I['a']) * $I['b'], 'z' => $I['b'] * Skein\silu($I['a'] + $I['b'])]);
        $want = array_map('nop_flat', $g->withBackend('reference')->compute($in));
        $got = array_map('nop_flat', $g->withBackend('ggml', ['device' => $name])->compute($in));
        $tol = $dt === DType::Float16 ? 4e-3 : 2e-6;
        foreach ($want as $k => $w) {
            $d = 0; $m = 1e-30;
            foreach ($w as $j => $v) { $d = max($d, abs($v - $got[$k][$j])); $m = max($m, abs($v)); }
            printf("%s %s silu-product %d: %s\n", $name, $dt->name, $k, $d <= $tol * $m ? 'within' : "differs by $d of $m");
        }
    }
}
?>
--EXPECTF--
%Aggml-vulkan:0 Float32 silu-product 0: within
ggml-vulkan:0 Float32 silu-product 1: within
ggml-vulkan:0 Float16 silu-product 0: within
ggml-vulkan:0 Float16 silu-product 1: within
