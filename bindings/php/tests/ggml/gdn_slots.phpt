--TEST--
ggml-cuda: the gated delta rule of several rows of a slot pool, advanced in place by the plugin's own kernel (round 85, gdn_slots.cu), at Qwen3.5-0.8B's dimensions (16 heads of 128): bit-equal outputs and states to ggml's path (gather, gated_delta_net, set_rows; option gdn_slots=off) for slots in order, permuted, with gaps, every slot of the pool, and one row; the pool's other rows untouched, byte for byte. Round 93: pools of Float16 states too (read into Float32, advanced in Float32, stored rounded), the same bit-equality, and the states and outputs within 1e-3 of the reference backend's rule over the Float16 pool
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no ggml-cuda device'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, Exp, GatedDeltaRule, Neg, SetRows, Sigmoid, Take};
$H = 16; $D = 128; $S = 6;
foreach ([DType::Float32, DType::Float16] as $sdt) foreach ([16, 4] as $Hk) {   // (round 92) key heads: one a value head, and one for four (the kernel reads key head h / 4; ggml's path repeats them)
$bytes = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $name) {
    $dev = new Skein\ggml\Device($name);
    foreach (['in order' => [0, 1, 2], 'permuted' => [2, 0, 1], 'with gaps' => [5, 1, 3], 'every slot' => [3, 1, 0, 2, 5, 4], 'one row' => [4]] as $what => $slots) {
        $B = count($slots);
        mt_srand(11 + $B);
        $I = ['q' => new Input('q', DType::Float32, [$B, 1, $Hk, $D]), 'k' => new Input('k', DType::Float32, [$B, 1, $Hk, $D]), 'v' => new Input('v', DType::Float32, [$B, 1, $H, $D]),
            'g' => new Input('g', DType::Float32, [$B, 1, $H]), 'b' => new Input('b', DType::Float32, [$B, 1, $H]),
            'pool' => new Input('pool', $sdt, [$S, $H, $D, $D]), 'slots' => new Input('slots', DType::Int64, [$B])];
        [$o, $sn] = array_values((new GatedDeltaRule($I['q'], $I['k'], $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), new Take($I['pool'], $I['slots'], 0)))->results);
        $g = new Graph(['o' => $o, 'pool' => new SetRows($I['pool'], $I['slots'], $sn)]);
        $in = ['q' => nop_rand([$B, 1, $Hk, $D]), 'k' => nop_rand([$B, 1, $Hk, $D]), 'v' => nop_rand([$B, 1, $H, $D]), 'g' => nop_rand([$B, 1, $H], 0.5), 'b' => nop_rand([$B, 1, $H], 0.5),
            'slots' => Buffer::fromString(pack('q*', ...$slots))->view(DType::Int64, [$B])];
        $pool0 = nop_rand([$S, $H, $D, $D], 0.3);
        if ($sdt === DType::Float16) $pool0 = (new Cast($pool0, DType::Float16))->compute();
        $p0 = $bytes($pool0);
        $got = [];
        foreach (['on', 'off'] as $mode) {
            $pool = $pool0->to($dev);   /* (written in place: a fresh copy each time) */
            [$out, $np] = (new Project(backend: 'ggml', options: ['device' => $name, 'gdn_slots' => $mode]))->compute($g, $in + ['pool' => $pool]);
            $got[$mode] = [$bytes($out), $bytes($np)];
        }
        $row = $sdt->byteSize() * $H * $D * $D;
        $untouched = true;
        for ($s = 0; $s < $S; $s++) if (!in_array($s, $slots, true)) $untouched = $untouched && substr($got['on'][1], $s * $row, $row) === substr($p0, $s * $row, $row);
        $moved = true;
        foreach ($slots as $s) $moved = $moved && substr($got['on'][1], $s * $row, $row) !== substr($p0, $s * $row, $row);
        $near = '';
        if ($sdt === DType::Float16 && $what === 'with gaps') {   /* the reference backend's rule over the Float16 pool (its decomposition: cast in, cast out) */
            [$ro, $rp] = (new Project(backend: 'reference'))->compute($g, $in + ['pool' => $pool0]);
            $f = fn($t, $dt) => unpack($dt === DType::Float16 ? 'e*' : 'g*', is_string($t) ? $t : $bytes($t));
            $err = 0.0;
            foreach ([[$f($ro, DType::Float32), $f($got['on'][0], DType::Float32)], [$f($rp, $sdt), $f($got['on'][1], $sdt)]] as [$a, $b]) foreach ($a as $i => $x) $err = max($err, abs($b[$i] - $x) / (1 + abs($x)));
            $near = $err <= 1e-3 ? ', within 1e-3 of the reference' : sprintf(', OFF the reference by %.2e', $err);
        }
        printf("%s %s %d key heads, %s: outputs %s, states %s, other rows %s%s%s\n", $name, $sdt->name, $Hk, $what, $got['on'][0] === $got['off'][0] ? 'bit-equal' : 'DIFFER', $got['on'][1] === $got['off'][1] ? 'bit-equal' : 'DIFFER',
            $untouched ? 'untouched' : 'CHANGED', $near, $moved ? '' : ' (a row of the run kept its old state)');
    }
}
}
?>
--EXPECTREGEX--
(ggml-cuda:\d+ Float(32|16) (16|4) key heads, (in order|permuted|with gaps|every slot|one row): outputs bit-equal, states bit-equal, other rows untouched(, within 1e-3 of the reference)?\n?)+
