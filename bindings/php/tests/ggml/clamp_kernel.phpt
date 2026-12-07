--TEST--
ggml: clamp() is one ggml kernel (require_kernels: claimed, not the decomposition's two compares and selects), the same values as the reference for Float32 and Float16, limits on both sides or one
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\DType;
use Skein\{Clamp, Graph, Input, Project};

mt_srand(5);
foreach ([DType::Float32, DType::Float16] as $dt) {
    $in = ['x' => nop_rand([3, 70], 12.0, $dt)];
    $x = new Input('x', $dt, [3, 70]);
    foreach (['both' => [-7.0, 7.0], 'min' => [-7.0, null], 'max' => [null, 7.0]] as $name => [$lo, $hi]) {
        $g = new Graph(['y' => new Clamp($x, $lo, $hi)]);
        $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
        foreach (Skein\backends()['ggml'] as $d) {
            if (str_starts_with($d, 'ggml-rpc')) continue;
            $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]))->compute($g, $in)[0]);
            $worst = 0.0; foreach ($want as $i => $w) $worst = max($worst, abs($w - $got[$i]));
            echo preg_replace('/:\d+$/', '', $d), " {$dt->name} $name: ", $worst == 0.0 ? 'equal' : "differs by $worst", "\n";
        }
    }
}
?>
--EXPECTREGEX--
(ggml-[a-z0-9]+ Float(32|16) (both|min|max): equal\n?)+
