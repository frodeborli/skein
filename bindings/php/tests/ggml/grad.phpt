--TEST--
ggml: gradients (Skein\grad(): the backward graphs of the primitives and of the named operations, which ggml runs as primitives: where, less, equal, max, scatter_add, update_slice with static and dynamic starts, take along any axis, pad, full, pow, erf) on every ggml device equal the reference backend's: within 1e-5 of the largest on ggml-cpu, within 5e-3 on the GPUs, whose Float32 products are not Float32 (ggml-cuda's in TF32, ggml-vulkan's operands staged as Float16)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/../grad.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{reshape, permute_dims, slice, pad, update_slice, exp, sin, erf, mul, pow, maximum, where, less, sum, max, matmul, take, concat, softmax, rms_norm, layer_norm, silu, gelu, rope, attention, attention_kv, causal_conv1d, gated_delta_rule};
mt_srand(9);
$x = fn($s, $sc = 1.0, $o = 0.0) => Skein\cast(gfd_rand($s, $sc, $o), DType::Float32)->compute();
$pos = gfd_ints([1], [4]);
$cases = [
    'slices, pads, concat' => [['a' => $x([5, 6])], fn($i) => [slice($i['a'], [[1, 4], [null, null, 2]]), pad($i['a'], [[1, 0], [0, 2]], 0.5), concat([$i['a'], exp($i['a'])], 1)]],
    'update_slice' => [['a' => $x([4, 5]), 'v' => $x([2, 3])], fn($i) => update_slice($i['a'], mul($i['v'], $i['v']), [1, 2])],
    'pow, erf, maximum, where' => [['a' => $x([3, 4], 1, 2), 'b' => $x([3, 4])], fn($i) => [pow($i['a'], $i['b']), erf($i['b']), maximum($i['a'], $i['b'] + 2.0), where(less($i['b'], 0.0), sin($i['a']), $i['b'])]],
    'max, sum' => [['a' => $x([3, 5])], fn($i) => [max($i['a'], 1), sum($i['a'], 0)]],
    'matmul, take' => [['a' => $x([3, 4]), 'b' => $x([4, 5])], fn($i) => [matmul($i['a'], $i['b']), take($i['b'], gfd_ints([3], [0, 3, 3]), 0), take($i['b'], gfd_ints([2], [4, 1]), 1)]],
    'cross-entropy (as skein-std writes it)' => [['a' => $x([5, 11], 3)], function ($i) {
        $s = $i['a'] - max($i['a'], 1, true);
        return Skein\neg(take(reshape($s - Skein\log(sum(exp($s), 1, true)), [-1]), gfd_ints([5], [0, 21, 25, 36, 51])));
    }],
    'norms, activations' => [['a' => $x([3, 8]), 'w' => $x([8])], fn($i) => [rms_norm($i['a'], $i['w']), layer_norm($i['a'], $i['w'], $i['w']), softmax($i['a']), silu($i['a']), gelu($i['a'])]],
    'rope' => [['a' => $x([1, 2, 3, 64])], fn($i) => rope($i['a'], gfd_ints([3], [0, 5, 40]), 10000.0)],
    'attention' => [['q' => $x([1, 4, 3, 16]), 'k' => $x([1, 2, 5, 16]), 'v' => $x([1, 2, 5, 16])], fn($i) => attention($i['q'], $i['k'], $i['v'], less(reshape(Skein\arange(0, 5), [1, 5]), reshape(Skein\arange(0, 3), [3, 1]) + 3))],
    'attention_kv (a dynamic position)' => [['q' => $x([1, 3, 64]), 'k' => $x([1, 3, 32]), 'v' => $x([1, 3, 32]), 'kc' => $x([1, 2, 9, 16]), 'vc' => $x([1, 2, 9, 16]), 'p' => $pos],
        fn($i) => attention_kv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $i['p'], 4, 2)],
    'causal_conv1d' => [['a' => $x([1, 3, 6]), 's' => $x([1, 6, 3]), 'w' => $x([6, 4])], fn($i) => causal_conv1d($i['a'], $i['s'], $i['w'], true)],
    'gated_delta_rule' => [['q' => $x([1, 3, 2, 8]), 'k' => $x([1, 3, 2, 8]), 'v' => $x([1, 3, 4, 8]), 'g' => $x([1, 3, 4], 0.5), 'b' => $x([1, 3, 4], 0.5), 's' => $x([1, 4, 8, 8], 0.3)],
        fn($i) => gated_delta_rule($i['q'], $i['k'], $i['v'], Skein\neg(exp($i['g'])), Skein\sigmoid($i['b']), $i['s'])],
];
$bad = 0;
foreach ($cases as $name => [$vals, $f]) {
    $ins = [];
    foreach ($vals as $k => $t) $ins[$k] = new Input($k, $t->dtype, $t->shape->toArray());
    $loss = null;
    $outs = $f($ins);
    foreach (is_array($outs) ? $outs : [$outs] as $o) {
        if (!gfd_isfloat($o->dtype)) continue;
        $r = Skein\cast(gfd_rand(gfd_compute($o, $vals)->shape->toArray()), DType::Float32)->compute();
        $term = sum(mul($o, $r));
        $loss = $loss === null ? $term : $loss + $term;
    }
    $wrt = array_filter($ins, fn($in) => gfd_isfloat($in->dtype));
    $g = new Graph(array_values(Skein\grad($loss, $wrt)) + ['loss' => $loss]);
    $want = array_map('gfd_flat', $g->withBackend('reference')->compute($vals));
    foreach (Skein\backends()['ggml'] as $d) {
        $tol = str_starts_with($d, 'ggml-cpu') ? 1e-5 : 5e-3;
        try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), $g->withBackend('ggml', ['device' => $d])->compute($vals)); }
        catch (Throwable $e) { $bad++; echo "$name on $d: ", $e->getMessage(), "\n"; continue; }
        foreach ($want as $j => $w) {
            $scale = \max(1e-30, \max(array_map('abs', $w)));
            $diff = 0.0;
            foreach ($w as $e => $v) $diff = \max($diff, \abs($v - $got[$j][$e]));
            if (!($diff <= $tol * $scale)) { $bad++; printf("%s on %s: output %s differs by %.3g of the largest\n", $name, $d, $j, $diff / $scale); }
        }
    }
}
echo $bad ? "$bad out of tolerance\n" : "every gradient within tolerance\n";
?>
--EXPECT--
every gradient within tolerance
