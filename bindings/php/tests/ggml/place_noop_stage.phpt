--TEST--
placement (compiler round 20): a stage whose operations are none on its device hands its input on to the stages that read it and is no stage. A quantised activation's two casts (to Q8_1 and back) are the value itself where the numerics resolve to exact; alone in a stage of the reference backend (Qwen4-35B-A3B over ggml-cuda and the reference backend) the run failed with "an output of stage N is not computed by it after the decompositions". The stages it stood between on one device are one stage (cleanup 7: they were two)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Tanh, Exp, Cast};
$dev = 'ggml:ggml-cpu:0'; $ref = 'reference:cpu';
$v = array_map(fn($i) => sin($i * 0.7), range(0, 31));
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [32]);
$in = new Input('x', DType::Float32, [32]);
$t = new Tanh($in);
$q = new Cast(new Cast($t, 'q8_1'), DType::Float32);     // tanh(x) itself under exact numerics
$qi = new Cast(new Cast($in, 'q8_1'), DType::Float32);   // the input itself
$cases = [
    'read by a later stage' => [['y' => new Exp($q)], ['y' => fn($a) => exp(tanh($a))]],
    'read by a later stage and a result' => [['y' => new Exp($q), 'q' => $q], ['y' => fn($a) => exp(tanh($a)), 'q' => fn($a) => tanh($a)]],
    'the last stage, a result' => [['q' => $q], ['q' => fn($a) => tanh($a)]],
    'a result that is an input' => [['q' => $qi, 'y' => $t], ['q' => fn($a) => $a, 'y' => fn($a) => tanh($a)]],
];
foreach ($cases as $name => [$outs, $want]) {
    $g = new Graph($outs);
    $p = new Project(backend: 'auto', options: ['devices' => [$dev, $ref], 'pins' => ['tanh' => $dev, 'exp' => $dev, 'cast' => $ref]]);
    $p->add($g, numerics: 'exact');
    $ok = true;
    for ($r = 0; $r < 2; $r++) {   // (the second run: the plan as it is kept)
        $o = $p->compute($g, ['x' => $x]);
        foreach (array_keys($outs) as $i => $k) foreach ($v as $j => $a) $ok = $ok && abs(array_values($o)[$i][$j] - $want[$k]($a)) < 1e-5;
    }
    echo "$name: ", $ok ? 'right' : 'WRONG', '; stages: ', implode(' | ', array_map(fn($s) => $s['device'] . ' ' . $s['operations'], $p->placement($g, ['x' => $x])['stages'])), "\n";
}
/* into destinations: the result that is an input is copied */
$g = new Graph($cases['a result that is an input'][0]);
$p = new Project(backend: 'auto', options: ['devices' => [$dev, $ref], 'pins' => ['tanh' => $dev, 'cast' => $ref]]);
$p->add($g, numerics: 'exact');
$dq = (new Buffer(128))->view(DType::Float32, [32]); $dy = (new Buffer(128))->view(DType::Float32, [32]);
$p->computeInto($g, ['q' => $dq, 'y' => $dy], ['x' => $x]);
$ok = true; foreach ($v as $j => $a) $ok = $ok && abs($dq[$j] - $a) < 1e-6 && abs($dy[$j] - tanh($a)) < 1e-5;
echo "into destinations: ", $ok ? 'right' : 'WRONG', "\n";
?>
--EXPECT--
read by a later stage: right; stages: ggml-cpu:0 2
read by a later stage and a result: right; stages: ggml-cpu:0 2
the last stage, a result: right; stages: ggml-cpu:0 1
a result that is an input: right; stages: ggml-cpu:0 1
into destinations: right
