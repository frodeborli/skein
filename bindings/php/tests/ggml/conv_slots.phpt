--TEST--
ggml-cuda: one token's causal convolution of several rows of a slot pool, the windows moved on in place by the plugin's own kernel (round 92, skein_conv_slots): bit-equal outputs and pools to ggml's path (gather, concat, ssm_conv, set_rows; option conv_slots=off) in Float16 and Float32, with and without silu, kernels of 3, 4 and 5 taps, a channel count ggml's kernel does not take (200: both paths the taps' products), slots in order, permuted, with gaps, every slot and one row (ternary round 3: one row by the own kernel too; it was ggml's path, a gather, a concat and a 122,880-byte copy a layer of the 27B's decode step), rows that start in their slot (the where of the model's state); the pool's other rows untouched, byte for byte
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{CausalConv1d, Equal, Reshape, SetRows, Take, Where};
$S = 6;
$bytes = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $name) {
    $dev = new Skein\ggml\Device($name);
    $bad = 0; $n = 0; $one = 0;
    foreach ([[DType::Float16, 7, 2048, true], [DType::Float32, 7, 256, false], [DType::Float16, 4, 384, true], [DType::Float32, 4, 384, true], [DType::Float16, 3, 256, false], [DType::Float32, 5, 128, false], [DType::Float16, 4, 1024, true], [DType::Float16, 4, 200, true]] as [$dt, $K, $C, $silu]) {
        foreach (['in order' => [0, 1, 2], 'permuted' => [2, 0, 1], 'with gaps' => [5, 1, 3], 'every slot' => [3, 1, 0, 2, 5, 4], 'one row' => [4]] as $what => $slots) {
            foreach ([false, true] as $fresh) {
                $B = count($slots);
                mt_srand(7 + $B + $K + $C);
                $I = ['x' => new Input('x', $dt, [$B, 1, $C]), 'w' => new Input('w', DType::Float32, [$C, $K]), 'pool' => new Input('pool', $dt, [$S, $C, $K - 1]),
                    'slots' => new Input('slots', DType::Int64, [$B]), 'pos' => new Input('pos', DType::Int64, [$B])];
                $state = new Take($I['pool'], $I['slots'], 0);
                if ($fresh) $state = new Where(new Reshape(new Equal($I['pos'], 0), [$B, 1, 1]), 0.0, $state);
                [$y, $sn] = array_values((new CausalConv1d($I['x'], $state, $I['w'], $silu))->results);
                $g = new Graph(['y' => $y, 'pool' => new SetRows($I['pool'], $I['slots'], $sn)]);
                $pos = array_map(fn($b) => $b === 1 ? 0 : 5 + $b, range(0, $B - 1));   /* (row 1 starts in its slot) */
                $in = ['x' => nop_rand([$B, 1, $C], 1.0, $dt), 'w' => nop_rand([$C, $K]), 'slots' => Buffer::fromString(pack('q*', ...$slots))->view(DType::Int64, [$B])];
                if ($fresh) $in['pos'] = Buffer::fromString(pack('q*', ...$pos))->view(DType::Int64, [$B]);
                $pool0 = nop_rand([$S, $C, $K - 1], 0.7, $dt);
                $p0 = $bytes($pool0);
                $got = [];
                foreach (['on', 'off'] as $mode) {
                    $pool = $pool0->to($dev);   /* (written in place: a fresh copy each time) */
                    $pr = new Project(backend: 'ggml', options: ['device' => $name, 'conv_slots' => $mode]);
                    [$out, $np] = $pr->compute($g, $in + ['pool' => $pool]);
                    $got[$mode] = [$bytes($out), $bytes($np)];
                    if ($mode === 'on' && $B === 1 && $C % 128 === 0 && $pr->stats($g)['plans'][0]['backend_info']['own_nodes'] > 0) $one++;
                }
                $row = ($dt === DType::Float16 ? 2 : 4) * $C * ($K - 1);
                $ok = $got['on'][0] === $got['off'][0] && $got['on'][1] === $got['off'][1] && strlen($got['on'][0]) === 4 * $B * $C / ($dt === DType::Float16 ? 2 : 1);
                for ($s = 0; $s < $S; $s++) if (!in_array($s, $slots, true)) $ok = $ok && substr($got['on'][1], $s * $row, $row) === substr($p0, $s * $row, $row);
                foreach ($slots as $s) $ok = $ok && substr($got['on'][1], $s * $row, $row) !== substr($p0, $s * $row, $row);
                $n++;
                if (!$ok) { $bad++; printf("%s %s K %d C %d %s%s: outputs %s, pools %s\n", $name, $dt->name, $K, $C, $what, $fresh ? ' (a fresh row)' : '', $got['on'][0] === $got['off'][0] ? 'bit-equal' : 'DIFFER', $got['on'][1] === $got['off'][1] ? 'bit-equal' : 'DIFFER'); }
            }
        }
    }
    printf("%s: %d cases, %d wrong; one row by the own kernel in %d of 14\n", $name, $n, $bad, $one);
}
?>
--EXPECTREGEX--
(ggml-cuda:\d+: 80 cases, 0 wrong; one row by the own kernel in 14 of 14\n?)+
