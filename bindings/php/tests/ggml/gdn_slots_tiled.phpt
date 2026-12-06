--TEST--
ggml-cuda (ternary round 3): the gated delta rule of rows of a slot pool whose key heads the graph tiles over the value heads (q and k each a concat of 4 copies of 4 heads, value head j reading key head j mod 4: Qwen3.5's GGUF order, and the Hugging Face checkpoints Qwen3_5::tiled() reorders) runs the plugin's own kernel (gdn_slots.cu) on the 4 heads, reading key head j mod 4: the concats are not computed (the plan has no more nodes than the same rule with the 16 heads given as inputs; it had two concats more), outputs and states bit-equal to ggml's path (option gdn_slots=off) and within 1e-4 of the reference backend's, Float32 and Float16 pools, one row and three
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
use Skein\{Cast, Concat, Exp, GatedDeltaRule, Neg, SetRows, Sigmoid, Take};
$H = 16; $Hk = 4; $D = 128; $S = 4;
$bytes = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
$name = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')))[0];
$dev = new Skein\ggml\Device($name);
foreach ([DType::Float32, DType::Float16] as $sdt) foreach ([[2], [3, 0, 1]] as $slots) {
    $B = count($slots);
    mt_srand(5 + $B);
    $I = ['q' => new Input('q', DType::Float32, [$B, 1, $Hk, $D]), 'k' => new Input('k', DType::Float32, [$B, 1, $Hk, $D]), 'v' => new Input('v', DType::Float32, [$B, 1, $H, $D]),
        'g' => new Input('g', DType::Float32, [$B, 1, $H]), 'b' => new Input('b', DType::Float32, [$B, 1, $H]),
        'pool' => new Input('pool', $sdt, [$S, $H, $D, $D]), 'slots' => new Input('slots', DType::Int64, [$B])];
    $rule = function ($q, $k) use ($I) {
        [$o, $sn] = array_values((new GatedDeltaRule($q, $k, $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), new Take($I['pool'], $I['slots'], 0)))->results);
        return new Graph(['o' => $o, 'pool' => new SetRows($I['pool'], $I['slots'], $sn)]);
    };
    $tiled = $rule(new Concat(array_fill(0, $H / $Hk, $I['q']), 2), new Concat(array_fill(0, $H / $Hk, $I['k']), 2));
    $given = $rule(new Input('q16', DType::Float32, [$B, 1, $H, $D]), new Input('k16', DType::Float32, [$B, 1, $H, $D]));
    $in = ['q' => nop_rand([$B, 1, $Hk, $D]), 'k' => nop_rand([$B, 1, $Hk, $D]), 'v' => nop_rand([$B, 1, $H, $D]), 'g' => nop_rand([$B, 1, $H], 0.5), 'b' => nop_rand([$B, 1, $H], 0.5),
        'slots' => Buffer::fromString(pack('q*', ...$slots))->view(DType::Int64, [$B])];
    $rep = fn($t) => (new Concat(array_fill(0, $H / $Hk, $t), 2))->compute();
    $pool0 = nop_rand([$S, $H, $D, $D], 0.3);
    if ($sdt === DType::Float16) $pool0 = (new Cast($pool0, DType::Float16))->compute();
    $got = $nodes = [];
    foreach (['on' => $tiled, 'off' => $tiled, 'given' => $given] as $mode => $g) {
        $p = new Project(backend: 'ggml', options: ['device' => $name, 'gdn_slots' => $mode === 'off' ? 'off' : 'on']);
        $x = $mode === 'given' ? ['q16' => $rep($in['q']), 'k16' => $rep($in['k'])] + array_diff_key($in, ['q' => 1, 'k' => 1]) : $in;
        [$out, $np] = $p->compute($g, $x + ['pool' => $pool0->to($dev)]);
        $got[$mode] = [$bytes($out), $bytes($np)];
        $nodes[$mode] = $p->stats($g)['plans'][0]['backend_info']['nodes'];
    }
    [$ro, $rp] = (new Project(backend: 'reference'))->compute($tiled, $in + ['pool' => $pool0]);
    $f = fn($s, $dt) => unpack($dt === DType::Float16 ? 'e*' : 'g*', $s);
    $err = 0.0;
    foreach ([[$f($bytes($ro), DType::Float32), $f($got['on'][0], DType::Float32)], [$f($bytes($rp), $sdt), $f($got['on'][1], $sdt)]] as [$a, $b]) foreach ($a as $i => $x) $err = max($err, abs($b[$i] - $x) / (1 + abs($x)));
    printf("%s %d rows: outputs %s, states %s, %s, nodes %s\n", $sdt->name, $B, $got['on'][0] === $got['off'][0] ? 'bit-equal' : 'DIFFER', $got['on'][1] === $got['off'][1] ? 'bit-equal' : 'DIFFER',
        $err <= 1e-4 ? 'as the reference' : sprintf('OFF the reference by %.2e', $err), $nodes['on'] <= $nodes['given'] ? 'no more than with the heads given' : "{$nodes['on']} against {$nodes['given']} with the heads given");
}
?>
--EXPECT--
Float32 1 rows: outputs bit-equal, states bit-equal, as the reference, nodes no more than with the heads given
Float32 3 rows: outputs bit-equal, states bit-equal, as the reference, nodes no more than with the heads given
Float16 1 rows: outputs bit-equal, states bit-equal, as the reference, nodes no more than with the heads given
Float16 3 rows: outputs bit-equal, states bit-equal, as the reference, nodes no more than with the heads given
