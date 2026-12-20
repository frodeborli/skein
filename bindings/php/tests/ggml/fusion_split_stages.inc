<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (compiler round 3) a program split over two devices of different code generation targets (fusion_split_stages*.phpt): each half's generated
 * kernels are formed from its own operations and compiled for its own device. */
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Exp, Maximum, Mul, Neg, RmsNorm, Sigmoid, Softmax, Sub, Tanh};

/* A model of two halves, its first half (tanh, exp, neg, sub) pinned to target $a ("ggml:ggml-cuda:0", "node:n1/ggml-cuda:0") and its second (rms_norm, maximum, sigmoid, mul, add, softmax)
 * to $b; on one device the cut lies inside one fusion group (the first half's value and the norm that reads it are one kernel there). Run for 5
 * rows and 1 (a symbolic dimension: the stages are compiled per size). Returns what differs from: two stages on $a and $b; generated kernels in a
 * stage exactly where $gen says its device runs them; the results of the reference backend and of $a alone. $more: more project options.
 * $some: only tanh, rms_norm, maximum, sigmoid and softmax are pinned, and the first half's value and the gate are results too (the placer puts the
 * rest; the kernels are not counted) */
function split_stages(string $a, string $b, array $gen, array $more = [], bool $some = false): string
{
    $F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
    $T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
    $H = 384;
    $x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
    $first = $some ? new Add(new Tanh($x), $r) : new Sub(new Tanh($x), new Exp(new Neg(new Tanh($r))));
    $h = new RmsNorm($first, $T32($F($H, 3.0), [$H]), 1e-6);
    $gate = new Add(new Mul(new Maximum($h, -0.5), new Sigmoid(new Mul($h, 1.702))), $h);
    if ($some) $gate = new Mul(new Maximum($h, -0.5), new Sigmoid(new Mul($h, 1.702)));
    $g = new Graph(['sm' => new Softmax($gate, -1)] + ($some ? ['gate' => $gate] : []));
    $pins = [];
    foreach ($some ? ['tanh'] : ['tanh', 'exp', 'neg', 'sub'] as $op) $pins[$op] = $a;
    foreach ($some ? ['rms_norm', 'maximum', 'sigmoid', 'softmax'] : ['rms_norm', 'maximum', 'sigmoid', 'mul', 'add', 'softmax'] as $op) $pins[$op] = $b;
    $split = new Project(backend: 'auto', options: ['devices' => [$a, $b], 'pins' => $pins] + $more);
    $host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
    $far = function (array $got, array $want) { $m = 0.0; foreach ($got as $i => $v) $m = max($m, abs($v - $want[$i]) / max(1.0, abs($want[$i]))); return $m; };
    $bad = [];
    [$be, $da] = explode(':', $a, 2);
    foreach ([5, 1] as $T) {
        $in = ['x' => $T32($F($T * $H, 1.0), [1, $T, $H]), 'r' => $T32($F($T * $H, 2.0), [1, $T, $H])];
        $ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
        $one = $host((new Project(backend: $be, options: ['device' => $da]))->compute($g, $in)[0]);
        $out = $host($split->compute($g, $in)[0]);
        $stages = $split->placement($g, $in)['stages'];
        $plans = $split->stats($g)['plans'];
        $info = end($plans)['stage_info'] ?? [];
        $on = implode(' | ', array_map(fn($s) => $s['backend'] . ':' . $s['device'], $stages));
        if ($on !== "$a | $b" || count($info) !== 2) { $bad[] = "T=$T: stages on $on (" . count($info) . " ran), not $a | $b"; continue; }
        if (!$some) foreach ([$a, $b] as $i => $d) {
            $k = $info[$i]['gen_kernels'] ?? -1;
            if ($gen[$d] ? $k < 1 : $k !== 0) $bad[] = "T=$T: $k generated kernels in the stage on $d";
        }
        if (($m = $far($out, $ref)) > 2e-5) $bad[] = "T=$T: $m from the reference";
        if (($m = $far($out, $one)) > 2e-5) $bad[] = "T=$T: $m from $a alone";
    }
    return $bad ? implode("\n", $bad) : ($some ? 'two stages; as on one device' : 'two stages, each with its own kernels; as on one device');
}
