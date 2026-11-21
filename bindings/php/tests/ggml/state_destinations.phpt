--TEST--
ggml: a delta-rule state computed in place (round 84: ggml's copy into the input's memory, which ggml-cuda fuses into its gated_delta_net), then into another destination, then in place again: every step's output and state as the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Exp, GatedDeltaRule, Neg, Sigmoid};
$bad = [];
foreach (Skein\backends()['ggml'] as $name) {
    if (str_starts_with($name, 'ggml-rpc')) continue;
    $d = new Skein\ggml\Device($name);
    [$dk, $hk, $hv] = [128, 2, 4];   /* (the head size ggml-cuda's fused kernel takes) */
    mt_srand(7);
    $I = ['q' => new Input('q', DType::Float32, [1, 1, $hk, $dk]), 'k' => new Input('k', DType::Float32, [1, 1, $hk, $dk]), 'v' => new Input('v', DType::Float32, [1, 1, $hv, $dk]),
        'g' => new Input('g', DType::Float32, [1, 1, $hv]), 'b' => new Input('b', DType::Float32, [1, 1, $hv]), 's' => new Input('s', DType::Float32, [1, $hv, $dk, $dk])];
    [$o, $sn] = array_values((new GatedDeltaRule($I['q'], $I['k'], $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), $I['s']))->results);
    $g = new Graph(['o' => $o, 's' => $sn]);
    $gp = new Project(backend: 'ggml', options: ['device' => $name]);
    $sref = nop_rand([1, $hv, $dk, $dk], 0.3);
    $sdev = $sref->to($d);
    $other = $sref->to($d);
    $out = Buffer::fromString(str_repeat("\0", 4 * $hv * $dk))->view(DType::Float32, [1, 1, $hv, $dk])->to($d);
    foreach (['in place', 'in place', 'another destination', 'in place', 'in place'] as $step => $how) {
        $in = ['q' => nop_rand([1, 1, $hk, $dk]), 'k' => nop_rand([1, 1, $hk, $dk]), 'v' => nop_rand([1, 1, $hv, $dk]), 'g' => nop_rand([1, 1, $hv], 0.5), 'b' => nop_rand([1, 1, $hv], 0.5)];
        $w = (new Project(backend: 'reference'))->compute($g, $in + ['s' => $sref]);
        $sref = $w[1];
        if ($how === 'in place') $gp->computeInto($g, ['o' => $out, 's' => $sdev], $in + ['s' => $sdev]);
        else { $gp->computeInto($g, ['o' => $out, 's' => $other], $in + ['s' => $sdev]); [$sdev, $other] = [$other, $sdev]; }
        foreach ([[$w[0], $out, 'output'], [$sref, $sdev, 'state']] as [$a, $b, $what]) {
            $a = nop_flat($a); $b = nop_flat($b); $worst = 0.0;
            foreach ($a as $j => $x) $worst = max($worst, abs($x - $b[$j]));
            if (!($worst < 1e-4)) $bad[] = "$name step $step ($how): $what differs by $worst";
        }
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "done\n";
?>
--EXPECT--
done
