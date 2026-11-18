--TEST--
ggml: silu(a) * b and gelu(a) * b (tanh and erf), which the plugin fuses into one kernel (ggml's SWIGLU, GEGLU; not the tanh GEGLU on the CPU), equal the reference backend within silu's and gelu's contracts
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\DType;
use Skein\{Graph, Input, Project};
use Skein\{Gelu, Silu};
foreach (Skein\backends()['ggml'] as $name) {
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['a' => nop_rand([3, 64], 4, $dt), 'b' => nop_rand([3, 64], 2, $dt)];
        $I = ['a' => new Input('a', $dt, [3, 64]), 'b' => new Input('b', $dt, [3, 64])];
        $g = new Graph(['y' => new Silu($I['a']) * $I['b'], 'z' => $I['b'] * new Silu($I['a'] + $I['b']), 'g' => new Gelu($I['a'], true) * $I['b'], 'h' => new Gelu($I['a']) * $I['b']]);
        $want = array_map('nop_flat', (new Project(backend: 'reference'))->compute($g, $in));
        $got = array_map('nop_flat', (new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, $in));
        $tol = $dt === DType::Float16 ? 4e-3 : 2e-6;
        foreach ($want as $k => $w) {
            $d = 0; $m = 1e-30;
            foreach ($w as $j => $v) { $d = max($d, abs($v - $got[$k][$j])); $m = max($m, abs($v)); }
            printf("%s %s glu-product %d: %s\n", $name, $dt->name, $k, $d <= $tol * $m ? 'within' : "differs by $d of $m");
        }
    }
}
?>
--EXPECTREGEX--
((ggml-[a-z]+:\d+ Float(32|16) glu-product [0-3]: within\n?){8})+
