--TEST--
ggml (ternary round 2): a delta-rule state zeroed by a plan's constant output (Full 0: a Generator's reset) is read by the rule's plan, which holds states in ggml's order, without being turned around (zeros are the same in either order), and computes as the reference; a later write of other values (a step of the rule in place, a copy from the host) is turned around again where needed. Before, every reset state was transposed on the device at the next run (two stream synchronisations a state: 96 of a 27B prefill's 230)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Exp, Full, GatedDeltaRule, Neg, Sigmoid};
$hk = 2; $hv = 4; $dk = 16;
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    mt_srand(9);
    $I = ['q' => new Input('q', DType::Float32, [1, 1, $hk, $dk]), 'k' => new Input('k', DType::Float32, [1, 1, $hk, $dk]), 'v' => new Input('v', DType::Float32, [1, 1, $hv, $dk]),
        'g' => new Input('g', DType::Float32, [1, 1, $hv]), 'b' => new Input('b', DType::Float32, [1, 1, $hv]), 's' => new Input('s', DType::Float32, [1, $hv, $dk, $dk])];
    [$o, $sn] = array_values((new GatedDeltaRule($I['q'], $I['k'], $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), $I['s']))->results);
    $g = new Graph(['o' => $o, 's' => $sn]);
    $zero = new Graph(['s' => new Full([1, $hv, $dk, $dk], 0, DType::Float32)]);
    $gp = new Project(backend: 'ggml', options: ['device' => $name]);
    $sdev = nop_rand([1, $hv, $dk, $dk], 0.3)->to($d);
    $out = Buffer::fromString(str_repeat("\0", 4 * $hv * $dk))->view(DType::Float32, [1, 1, $hv, $dk])->to($d);
    $bad = [];
    $sref = null;
    foreach (['reset', 'step', 'step', 'reset', 'step', 'host', 'step', 'reset', 'step'] as $n => $what) {
        if ($what === 'reset') { $gp->computeInto($zero, ['s' => $sdev], []); $sref = nop_rand([1, $hv, $dk, $dk], 0.0); }
        elseif ($what === 'host') { $sref = nop_rand([1, $hv, $dk, $dk], 0.3); Skein\copy_into($sdev, $sref); }
        else {
            $in = ['q' => nop_rand([1, 1, $hk, $dk]), 'k' => nop_rand([1, 1, $hk, $dk]), 'v' => nop_rand([1, 1, $hv, $dk]), 'g' => nop_rand([1, 1, $hv], 0.5), 'b' => nop_rand([1, 1, $hv], 0.5)];
            $w = (new Project(backend: 'reference'))->compute($g, $in + ['s' => $sref]);
            $sref = $w[1];
            $gp->computeInto($g, ['o' => $out, 's' => $sdev], $in + ['s' => $sdev]);
            $a = nop_flat($w[0]); $b = nop_flat($out); $e = 0.0;
            foreach ($a as $j => $x) $e = max($e, abs($x - $b[$j]));
            if ($e > 1e-4) $bad[] = "$what $n: outputs differ by $e";
        }
        $a = nop_flat($sref); $b = nop_flat($sdev); $e = 0.0;   // (read back: in its own order whatever the device holds)
        foreach ($a as $j => $x) $e = max($e, abs($x - $b[$j]));
        if ($e > 1e-4) $bad[] = "$what $n: state differs by $e";
    }
    echo "$name: ", $bad ? implode('; ', $bad) : 'as the reference after every reset, step and copy', "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: as the reference after every reset, step and copy\n?)+
