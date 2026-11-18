--TEST--
grad(): every primitive's and named operation's gradient against central finite differences (Float64)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/grad.inc';
use Buffers\DType;
use Skein\{Adamw, Add, Arange, Attention, AttentionKv, BroadcastTo, Cast, CausalConv1d, Concat, Contiguous, Cos, CrossEntropy, Div, Erf, Exp, Flip, GatedDeltaRule, Gelu, LayerNorm, Less, Log, MatMul, MatMulNbits, Max, Maximum, Mul, Neg, Pad, Permute, Pow, Prod, Reciprocal, Remainder, Reshape, RmsNorm, Rope, RopeTables, ScatterAdd, Sigmoid, Silu, Sin, Slice, Softmax, Softplus, Sqrt, Sub, Sum, Take, Tanh, UpdateSlice, Where, Reduction};

$results = [];
foreach ([5, 6, 7] as $seed) {   /* three draws of the values */
mt_srand($seed);
$x = fn($s = [3, 4], $sc = 1.0, $o = 0.0) => gfd_rand($s, $sc, $o);
$cases = [
    'reshape' => [['a' => $x()], fn($i) => new Reshape($i['a'], [2, 6])],
    'permute' => [['a' => $x([2, 3, 4])], fn($i) => new Permute($i['a'], [2, 0, 1])],
    'broadcast_to' => [['a' => $x([3, 1])], fn($i) => new BroadcastTo($i['a'], [2, 3, 4])],
    'slice' => [['a' => $x([5, 6])], fn($i) => [new Slice($i['a'], [[1, 4], [null, -2]]), $i['a'][2]]],
    'slice steps' => [['a' => $x([5, 7])], fn($i) => [new Slice($i['a'], [[null, null, 2], [6, 0, -2]]), new Slice($i['a'], [[1, 4], [null, null, -1]]), new Slice($i['a'], [[-1, null, -3], [1, 6, 3]])]],
    'pad' => [['a' => $x()], fn($i) => new Pad($i['a'], [[1, 0], [2, 3]], 7.0)],
    'flip' => [['a' => $x()], fn($i) => new Flip($i['a'], 1)],
    'update_slice' => [['a' => $x([4, 5]), 'v' => $x([2, 3])], fn($i) => new UpdateSlice($i['a'], $i['v'] * $i['v'], [1, 2])],
    'contiguous' => [['a' => $x()], fn($i) => new Contiguous(new Permute($i['a'], [1, 0]))],
    'unary' => [['a' => $x([4, 5]), 'p' => $x([4, 5], 1, 2)], fn($i) => [new Neg($i['a']), new Exp($i['a']), new Log($i['p']), new Sqrt($i['p']), new Sin($i['a']), new Cos($i['a']), new Tanh($i['a']),
        new Erf($i['a']), new Sigmoid($i['a']), new Reciprocal($i['p'])]],
    'binary broadcast' => [['a' => $x([3, 4]), 'b' => $x([4], 1, 2)], fn($i) => [new Add($i['a'], $i['b']), new Sub($i['b'], $i['a']), new Mul($i['a'], $i['b']), new Div($i['a'], $i['b']),
        new Pow($i['b'], $i['a']), new Maximum($i['a'], $i['b'] - 2), new Add($i['a'], 2.5) * 3.0]],
    'remainder' => [['a' => $x([3, 4], 3, 5), 'b' => $x([3, 4], 0.3, 1.7)], fn($i) => new Remainder($i['a'], $i['b'])],
    'where' => [['a' => $x(), 'b' => $x()], fn($i) => new Where(new Less($i['a'], $i['b']), $i['a'] * 2.0, $i['b'])],
    'cast Float32 round trip' => [['a' => $x()], fn($i) => new Cast(new Cast($i['a'], DType::Float32), DType::Float64), 1e-5, 1e-2],   /* (the differences rounded to Float32) */
    'Float32 input' => [['a' => (new Cast($x(), DType::Float32))->compute()], fn($i) => new Exp($i['a']) * 2.0, 1e-4, 1e-2],
    'sum' => [['a' => $x([2, 3, 4])], fn($i) => [new Sum($i['a']), new Sum($i['a'], 1), new Sum($i['a'], [0, 2], true)]],
    'max' => [['a' => $x([3, 5])], fn($i) => [new Max($i['a'], 1), new Max($i['a'])]],
    'prod' => [['a' => $x([3, 4], 1, 1.5)], fn($i) => [new Prod($i['a'], 1), new Prod($i['a'], 0, true)]],
    'matmul' => [['a' => $x([2, 3, 4]), 'b' => $x([4, 5]), 'v' => $x([5])], fn($i) => [new MatMul($i['a'], $i['b']), new MatMul($i['b'], $i['v']), new MatMul($i['v'], new Permute($i['b'], [1, 0]))]],
    'matmul batch broadcast' => [['a' => $x([3, 4]), 'b' => $x([2, 4, 5])], fn($i) => new MatMul($i['a'], $i['b'])],
    'take' => [['a' => $x([4, 3])], fn($i) => [new Take($i['a'], gfd_ints([5], [0, 3, 3, 1, 0])), new Take($i['a'], gfd_ints([2, 2], [2, 0, 1, 2]), 1)]],
    'scatter_add' => [['a' => $x([4, 3]), 'u' => $x([5, 3])], fn($i) => new ScatterAdd($i['a'], gfd_ints([5], [0, 3, 3, 1, 0]), $i['u'])],
    'concat' => [['a' => $x([2, 3]), 'b' => $x([4, 3])], fn($i) => new Concat([$i['a'], $i['b'], $i['a']], 0)],
    'topk values' => [['a' => $x([3, 6]), 'v' => $x([7])], fn($i) => [new Skein\Topk($i['a'], 2), new Skein\Topk($i['v'], 3, -1, false)]],
    'reused values' => [['a' => $x([3])], fn($i) => new Mul(new Exp($i['a']), new Sin($i['a'])) + $i['a'] * $i['a'] * $i['a']],
];
/* the named operations: through their decompositions */
$pos = gfd_ints([1], [4]);
$cases += [
    'rms_norm' => [['a' => $x([2, 3, 8]), 'w' => $x([8])], fn($i) => [new RmsNorm($i['a'], $i['w']), new RmsNorm($i['a'], $i['w'], 1e-6, true), new RmsNorm($i['a'])]],
    'layer_norm' => [['a' => $x([3, 8]), 'w' => $x([8]), 'b' => $x([8])], fn($i) => new LayerNorm($i['a'], $i['w'], $i['b'])],
    'softmax' => [['a' => $x([3, 7], 3)], fn($i) => [new Softmax($i['a']), new Softmax($i['a'], 0)]],
    'silu gelu softplus' => [['a' => $x([4, 6], 3)], fn($i) => [new Silu($i['a']), new Gelu($i['a']), new Gelu($i['a'], true), new Softplus($i['a'])]],
    'rope' => [['a' => $x([1, 2, 3, 8])], fn($i) => [new Rope($i['a'], gfd_ints([3], [0, 5, 40]), 10000.0), new Rope($i['a'], gfd_ints([3], [1, 2, 3]), 500.0, 4, true)]],
    'rope_tables' => [['a' => $x([1, 2, 3, 8]), 'c' => $x([3, 4]), 's' => $x([3, 4])], fn($i) => [new RopeTables($i['a'], $i['c'], $i['s'], 4), new RopeTables($i['a'], $i['c'], $i['s'], 4, true)]],
    'attention' => [['q' => $x([1, 4, 3, 8]), 'k' => $x([1, 2, 5, 8]), 'v' => $x([1, 2, 5, 6])],
        fn($i) => [new Attention($i['q'], $i['k'], $i['v']), new Attention($i['q'], $i['k'], $i['v'], new Less(new Reshape(new Arange(0, 3), [3, 1]) + 2, new Reshape(new Arange(0, 5), [1, 5])))]],
    'attention causal' => [['q' => $x([1, 4, 3, 8]), 'k' => $x([1, 2, 5, 8]), 'v' => $x([1, 2, 5, 6])], fn($i) => [new Attention($i['q'], $i['k'], $i['v'], null, null, true), new Attention($i['q'], $i['q'], $i['q'], null, 0.5, true)]],
    'attention_kv heads' => [['q' => $x([1, 3, 4 * 8]), 'k' => $x([1, 3, 2 * 8]), 'v' => $x([1, 3, 2 * 8]), 'kc' => $x([1, 2, 9, 8]), 'vc' => $x([1, 2, 9, 8])],
        fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 4, 2))->results)],
    'attention_kv positions window' => [['q' => $x([1, 3, 4 * 8]), 'k' => $x([1, 3, 2 * 8]), 'v' => $x([1, 3, 2 * 8]), 'kc' => $x([1, 9, 2, 8]), 'vc' => $x([1, 9, 2, 8])],
        fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 4, 2, null, 3, 'positions'))->results)],
    'gated_delta_rule' => [['q' => $x([1, 3, 2, 8]), 'k' => $x([1, 3, 2, 8]), 'v' => $x([1, 3, 4, 4]), 'g' => $x([1, 3, 4], 0.5), 'b' => $x([1, 3, 4], 0.5), 's' => $x([1, 4, 8, 4], 0.3)],
        fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['g'])), new Sigmoid($i['b']), $i['s']))->results)],
    'gated_delta_rule T=1, no l2' => [['q' => $x([1, 1, 2, 8]), 'k' => $x([1, 1, 2, 8]), 'v' => $x([1, 1, 4, 4]), 'g' => $x([1, 1, 4], 0.5), 'b' => $x([1, 1, 4], 0.5), 's' => $x([1, 4, 8, 4], 0.3)],
        fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['g'])), new Sigmoid($i['b']), $i['s'], 0.3, false))->results)],
    'attention_kv T=1' => [['q' => $x([1, 1, 2 * 8]), 'k' => $x([1, 1, 8]), 'v' => $x([1, 1, 8]), 'kc' => $x([1, 1, 6, 8]), 'vc' => $x([1, 1, 6, 8])],
        fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 2, 1))->results)],
    'cross_entropy' => [['a' => $x([5, 11], 3)], fn($i) => new CrossEntropy($i['a'], gfd_ints([5], [0, 10, 3, 3, 7]))],
    'cross_entropy [B, T, V]: sum, none, ignore_index, one row' => [['a' => $x([2, 3, 7], 3)], fn($i) => [
        new CrossEntropy($i['a'], gfd_ints([2, 3], [0, -100, 6, 3, 3, -100]), Reduction::Mean, -100), new CrossEntropy($i['a'], gfd_ints([2, 3], [0, 1, 6, 3, 3, 2]), Reduction::Sum),
        new CrossEntropy($i['a'], gfd_ints([2, 3], [0, 1, 6, 3, 3, 2]), Reduction::None, 3), new CrossEntropy($i['a'][1][2], gfd_ints([], [4]))]],
    'adamw (p, g, m, v)' => [['p' => $x([6]), 'g' => $x([6]), 'm' => $x([6], 0.1), 'v' => $x([6], 0.1, 0.2)], fn($i) => array_values((new Adamw($i['p'], $i['g'], $i['m'], $i['v'], Buffers\Buffer::fromString(pack('e', 3.0))->view(DType::Float64, []), 0.1, 0.9, 0.99, 1e-3, 0.05))->results)],
    'causal_conv1d' => [['a' => $x([1, 3, 6]), 's' => $x([1, 6, 3]), 'w' => $x([6, 4])], fn($i) => [...array_values((new CausalConv1d($i['a'], $i['s'], $i['w']))->results), new CausalConv1d($i['a'], $i['s'], $i['w'], true)]],
];
$nb = ''; for ($j = 0; $j < 8 * 64 / 2; $j++) $nb .= chr(mt_rand(0, 255));
$W = Buffers\Buffer::fromString($nb, false)->view(DType::UInt4, [8, 64]);
$cases['matmul_nbits (x; the weight frozen; Float32 inside)'] = [['a' => $x([2, 64])], fn($i) => new MatMulNbits($i['a'], $W, $x([8, 2], 0.05), null, 8, 64, 32), 1e-4, 1e-2];
foreach ($cases as $name => $c) {
    $r = gfd_check($name, ...$c);
    if (!isset($results[$name]) || $results[$name] === "$name: ok") $results[$name] = $r;
}
}
echo implode("\n", $results), "\n";
--EXPECT--
reshape: ok
permute: ok
broadcast_to: ok
slice: ok
slice steps: ok
pad: ok
flip: ok
update_slice: ok
contiguous: ok
unary: ok
binary broadcast: ok
remainder: ok
where: ok
cast Float32 round trip: ok
Float32 input: ok
sum: ok
max: ok
prod: ok
matmul: ok
matmul batch broadcast: ok
take: ok
scatter_add: ok
concat: ok
topk values: ok
reused values: ok
rms_norm: ok
layer_norm: ok
softmax: ok
silu gelu softplus: ok
rope: ok
rope_tables: ok
attention: ok
attention causal: ok
attention_kv heads: ok
attention_kv positions window: ok
gated_delta_rule: ok
gated_delta_rule T=1, no l2: ok
attention_kv T=1: ok
cross_entropy: ok
cross_entropy [B, T, V]: sum, none, ignore_index, one row: ok
adamw (p, g, m, v): ok
causal_conv1d: ok
matmul_nbits (x; the weight frozen; Float32 inside): ok
