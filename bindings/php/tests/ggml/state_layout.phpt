--TEST--
ggml: a delta-rule state kept on the device from step to step (held in ggml's order, transposed per head) computes as the reference backend, and reads back in its own order
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Exp, GatedDeltaRule, Neg, Sigmoid};
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    foreach ([[16, 2, 4], [64, 2, 2]] as [$dk, $hk, $hv]) {
        mt_srand(5);
        $I = ['q' => new Input('q', DType::Float32, [1, 1, $hk, $dk]), 'k' => new Input('k', DType::Float32, [1, 1, $hk, $dk]), 'v' => new Input('v', DType::Float32, [1, 1, $hv, $dk]),
            'g' => new Input('g', DType::Float32, [1, 1, $hv]), 'b' => new Input('b', DType::Float32, [1, 1, $hv]), 's' => new Input('s', DType::Float32, [1, $hv, $dk, $dk])];
        [$o, $sn] = array_values((new GatedDeltaRule($I['q'], $I['k'], $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), $I['s']))->results);
        $g = new Graph(['o' => $o, 's' => $sn]);
        $gp = new Project(backend: 'ggml', options: ['device' => $name]);
        $sref = nop_rand([1, $hv, $dk, $dk], 0.3);
        $sdev = $sref->to($d);
        $out = Buffer::fromString(str_repeat("\0", 4 * $hv * $dk))->view(DType::Float32, [1, 1, $hv, $dk])->to($d);
        $worst = 0.0;
        for ($step = 0; $step < 4; $step++) {
            $in = ['q' => nop_rand([1, 1, $hk, $dk]), 'k' => nop_rand([1, 1, $hk, $dk]), 'v' => nop_rand([1, 1, $hv, $dk]), 'g' => nop_rand([1, 1, $hv], 0.5), 'b' => nop_rand([1, 1, $hv], 0.5)];
            $w = (new Project(backend: 'reference'))->compute($g, $in + ['s' => $sref]);
            $sref = $w[1];
            $gp->computeInto($g, ['o' => $out, 's' => $sdev], $in + ['s' => $sdev]);   /* the state stays on the device, in place */
            $a = nop_flat($w[0]); $b = nop_flat($out);
            foreach ($a as $j => $x) $worst = max($worst, abs($x - $b[$j]));
        }
        $a = nop_flat($sref); $b = nop_flat($sdev);
        $ws = 0.0; foreach ($a as $j => $x) $ws = max($ws, abs($x - $b[$j]));
        printf("%s dk=%d: outputs %s, state %s\n", $name, $dk, $worst < 1e-4 ? 'as the reference' : "differ by $worst", $ws < 1e-4 ? 'as the reference' : "differs by $ws");
    }
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+ dk=16: outputs as the reference, state as the reference\nggml-[a-z]+:\d+ dk=64: outputs as the reference, state as the reference\n?)+
