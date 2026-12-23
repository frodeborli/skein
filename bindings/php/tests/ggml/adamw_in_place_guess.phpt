--TEST--
placement + ggml (compiler round 14): an AdamW step whose new weights and moments go into the tensors they came from is laid out BEFORE its first
run as that run binds it: the placement tells the stage's backend which results are written into which inputs (the stage option in_place, from
the run's destinations), and the plan's working memory is measured and reserved without them. The guess was the step with its new weights and
moments as values of the graph (Qwen3-0.6B: 9.7 GB guessed and reserved on the card where the step holds 3.7; the card's peak in the first step
20.9 GB, now 15.0), so a first plan could split a step that fits. Also after an estimate (placement() before the run prepared the stage without
the destinations) and when placement() is asked with the destinations before any run (its figure is then the one measured after the run); a
declaration the run does not keep (other destinations) costs nothing but the figure, which is measured again
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Adamw, Graph, Input, Project, MatMul, Sum};
use function Skein\grad;
$N = 1024;
$mb = $N * $N * 4;
foreach (Skein\backends()['ggml'] as $dev) {
    if (!in_array($dev, ['ggml-cuda:0', 'ggml-vulkan:0'], true)) continue;
    $d = new Skein\ggml\Device($dev);
    $z = fn(array $shape, float $v) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $v * sin($i), range(1, array_product($shape)))))->view(DType::Float32, $shape)->to($d);
    $step = function () use ($N) {
        $x = new Input('x', DType::Float32, [64, $N]);
        $w = new Input('w', DType::Float32, [$N, $N]);
        $loss = new Sum(new MatMul($x, $w));
        $gr = grad($loss, ['w' => $w]);
        [$w2, $m2, $v2] = array_values((new Adamw($w, $gr['w'], new Input('m', DType::Float32, [$N, $N]), new Input('v', DType::Float32, [$N, $N]), new Input('t', DType::Float32, [])))->results);
        return new Graph(['loss' => $loss, 'w' => $w2, 'm' => $m2, 'v' => $v2]);
    };
    $ins = fn() => ['x' => $z([64, $N], 1.0), 'w' => $z([$N, $N], 0.5), 'm' => $z([$N, $N], 0.01), 'v' => $z([$N, $N], 0.001), 't' => Buffer::fromString(pack('g', 1))->view(DType::Float32, [])];
    $vals = fn($in) => array_map(fn($k) => $in[$k]->to(CpuDevice::get())->buffer->toString(), ['w', 'm', 'v']);   // (the bytes: the moments of sines hold NaN)
    $same = function ($a, $b) { foreach ([0, 1, 2] as $k) if ($a[$k] !== $b[$k]) return false; return true; };
    $res = [];
    // (the estimate first in the process, compiler round 15: the stage it prepared is then one the run's plan would take as it is, begun
    // without the destinations. It is dropped when the run names them. After another plan of the step in the process the estimate's
    // stage is prepared again anyway, and that case alone did not fail with the stage kept: guess 4.16 weights, measured 1.66)
    foreach (['after an estimate, the first plan', 'in place', 'after an estimate', 'asked with its destinations'] as $case) {
        $g = $step(); $in = $ins();
        $p = new Project(backend: 'auto', options: ['devices' => ["ggml:$dev"]]);
        $loss = $z([], 0);
        $into = ['loss' => $loss, 'w' => $in['w'], 'm' => $in['m'], 'v' => $in['v']];
        if (str_starts_with($case, 'after an estimate')) $p->placement($g, $in);
        $asked = $case === 'asked with its destinations' ? $p->placement($g, $in, $into)['stages'][0] : null;   // (as the Trainer asks whether a step fits)
        $p->computeInto($g, $into, $in);
        $s = $p->placement($g)['stages'][0];
        if ($asked && $asked['temporary'] !== $s['temporary']) printf("%s: asked before the run: %s %d, measured %d\n", $dev, $asked['temporary_source'], $asked['temporary'], $s['temporary']);
        $res[$case] = $vals($in);
        printf("%s, %s: %s; the guess before the run is the measure: %s; under two weights: %s\n", $dev, $case, $s['temporary_source'],
            var_export($s['temporary_guess'] === $s['temporary'], true), var_export($s['temporary'] < 2 * $mb, true));
        if (getenv('SKEIN_TEST_VERBOSE')) printf("  (guess %.2f, measured %.2f weights)\n", $s['temporary_guess'] / $mb, $s['temporary'] / $mb);
    }
    // a declaration the run does not keep: the plugin told that results 1, 2, 3 go into inputs' memory, run with destinations of their own
    $ord = array_keys($step()->inputs);
    $decl = implode(',', array_map(fn($k, $n) => ($k + 1) . ':' . array_search($n, $ord), [0, 1, 2], ['w', 'm', 'v']));
    $gb = [];
    foreach (['declared' => ['in_place' => $decl], 'plain' => []] as $case => $o) {
        $g = $step(); $in = $ins();
        $p = new Project(backend: 'ggml', options: ['device' => $dev] + $o);
        $out = $p->compute($g, $in);
        $res[$case] = array_map(fn($k) => $out[$k]->to(CpuDevice::get())->buffer->toString(), [1, 2, 3]);
        $gb[$case] = $p->plan($g)['plans'][0]['info']['graph_bytes'];
    }
    printf("%s, declared and run elsewhere: the same values: %s; the plan's memory as without the declaration: %s\n", $dev, var_export($same($res['declared'], $res['plain']), true), var_export($gb['declared'] === $gb['plain'], true));
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%s; %.2f, %.2f weights)\n", $decl, $gb['declared'] / $mb, $gb['plain'] / $mb);
    printf("%s: the same values in place: %s\n", $dev, var_export($same($res['in place'], $res['plain']) && $same($res['in place'], $res['after an estimate']), true));
}
?>
--EXPECTREGEX--
(ggml-(cuda|vulkan):0, after an estimate, the first plan: measured; the guess before the run is the measure: true; under two weights: true
ggml-\2:0, in place: measured; the guess before the run is the measure: true; under two weights: true
ggml-\2:0, after an estimate: measured; the guess before the run is the measure: true; under two weights: true
ggml-\2:0, asked with its destinations: measured; the guess before the run is the measure: true; under two weights: true
ggml-\2:0, declared and run elsewhere: the same values: true; the plan's memory as without the declaration: true
ggml-\2:0: the same values in place: true\n?)+
