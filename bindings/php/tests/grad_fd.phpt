--TEST--
grad(): every primitive's and named operation's gradient against central finite differences (Float64)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/grad.inc';
use Buffers\DType;
use function Skein\{reshape, permute_dims, broadcast_to, slice, pad, flip, update_slice, neg, exp, log, sqrt, sin, cos, tanh, erf, sigmoid, reciprocal,
    add, sub, mul, div, pow, maximum, remainder, where, less, cast, sum, max, prod, matmul, take, contiguous, scatter_add, concat, topk};
use function Skein\{rms_norm, layer_norm, softmax, silu, gelu, softplus, rope, rope_tables, attention, attention_kv, gated_delta_rule, causal_conv1d, matmul_nbits};
$results = [];
foreach ([5, 6, 7] as $seed) {   /* three draws of the values */
mt_srand($seed);
$x = fn($s = [3, 4], $sc = 1.0, $o = 0.0) => gfd_rand($s, $sc, $o);
$cases = [
    'reshape' => [['a' => $x()], fn($i) => reshape($i['a'], [2, 6])],
    'permute_dims' => [['a' => $x([2, 3, 4])], fn($i) => permute_dims($i['a'], [2, 0, 1])],
    'broadcast_to' => [['a' => $x([3, 1])], fn($i) => broadcast_to($i['a'], [2, 3, 4])],
    'slice' => [['a' => $x([5, 6])], fn($i) => [slice($i['a'], [[1, 4], [null, -2]]), $i['a'][2]]],
    'slice steps' => [['a' => $x([5, 7])], fn($i) => [slice($i['a'], [[null, null, 2], [6, 0, -2]]), slice($i['a'], [[1, 4], [null, null, -1]]), slice($i['a'], [[-1, null, -3], [1, 6, 3]])]],
    'pad' => [['a' => $x()], fn($i) => pad($i['a'], [[1, 0], [2, 3]], 7.0)],
    'flip' => [['a' => $x()], fn($i) => flip($i['a'], 1)],
    'update_slice' => [['a' => $x([4, 5]), 'v' => $x([2, 3])], fn($i) => update_slice($i['a'], $i['v'] * $i['v'], [1, 2])],
    'contiguous' => [['a' => $x()], fn($i) => contiguous(permute_dims($i['a'], [1, 0]))],
    'unary' => [['a' => $x([4, 5]), 'p' => $x([4, 5], 1, 2)], fn($i) => [neg($i['a']), exp($i['a']), log($i['p']), sqrt($i['p']), sin($i['a']), cos($i['a']), tanh($i['a']),
        erf($i['a']), sigmoid($i['a']), reciprocal($i['p'])]],
    'binary broadcast' => [['a' => $x([3, 4]), 'b' => $x([4], 1, 2)], fn($i) => [add($i['a'], $i['b']), sub($i['b'], $i['a']), mul($i['a'], $i['b']), div($i['a'], $i['b']),
        pow($i['b'], $i['a']), maximum($i['a'], $i['b'] - 2), add($i['a'], 2.5) * 3.0]],
    'remainder' => [['a' => $x([3, 4], 3, 5), 'b' => $x([3, 4], 0.3, 1.7)], fn($i) => remainder($i['a'], $i['b'])],
    'where' => [['a' => $x(), 'b' => $x()], fn($i) => where(less($i['a'], $i['b']), $i['a'] * 2.0, $i['b'])],
    'cast Float32 round trip' => [['a' => $x()], fn($i) => cast(cast($i['a'], DType::Float32), DType::Float64), 1e-5, 1e-2],   /* (the differences rounded to Float32) */
    'Float32 input' => [['a' => Skein\cast($x(), DType::Float32)->compute()], fn($i) => exp($i['a']) * 2.0, 1e-4, 1e-2],
    'sum' => [['a' => $x([2, 3, 4])], fn($i) => [sum($i['a']), sum($i['a'], 1), sum($i['a'], [0, 2], true)]],
    'max' => [['a' => $x([3, 5])], fn($i) => [max($i['a'], 1), max($i['a'])]],
    'prod' => [['a' => $x([3, 4], 1, 1.5)], fn($i) => [prod($i['a'], 1), prod($i['a'], 0, true)]],
    'matmul' => [['a' => $x([2, 3, 4]), 'b' => $x([4, 5]), 'v' => $x([5])], fn($i) => [matmul($i['a'], $i['b']), matmul($i['b'], $i['v']), matmul($i['v'], permute_dims($i['b'], [1, 0]))]],
    'matmul batch broadcast' => [['a' => $x([3, 4]), 'b' => $x([2, 4, 5])], fn($i) => matmul($i['a'], $i['b'])],
    'take' => [['a' => $x([4, 3])], fn($i) => [take($i['a'], gfd_ints([5], [0, 3, 3, 1, 0])), take($i['a'], gfd_ints([2, 2], [2, 0, 1, 2]), 1)]],
    'scatter_add' => [['a' => $x([4, 3]), 'u' => $x([5, 3])], fn($i) => scatter_add($i['a'], gfd_ints([5], [0, 3, 3, 1, 0]), $i['u'])],
    'concat' => [['a' => $x([2, 3]), 'b' => $x([4, 3])], fn($i) => concat([$i['a'], $i['b'], $i['a']], 0)],
    'topk values' => [['a' => $x([3, 6]), 'v' => $x([7])], fn($i) => [topk($i['a'], 2)[0], topk($i['v'], 3, -1, false)[0]]],
    'reused values' => [['a' => $x([3])], fn($i) => mul(exp($i['a']), sin($i['a'])) + $i['a'] * $i['a'] * $i['a']],
];
/* the named operations: through their decompositions */
$pos = gfd_ints([1], [4]);
$cases += [
    'rms_norm' => [['a' => $x([2, 3, 8]), 'w' => $x([8])], fn($i) => [rms_norm($i['a'], $i['w']), rms_norm($i['a'], $i['w'], 1e-6, true), rms_norm($i['a'])]],
    'layer_norm' => [['a' => $x([3, 8]), 'w' => $x([8]), 'b' => $x([8])], fn($i) => layer_norm($i['a'], $i['w'], $i['b'])],
    'softmax' => [['a' => $x([3, 7], 3)], fn($i) => [softmax($i['a']), softmax($i['a'], 0)]],
    'silu gelu softplus' => [['a' => $x([4, 6], 3)], fn($i) => [silu($i['a']), gelu($i['a']), gelu($i['a'], true), softplus($i['a'])]],
    'rope' => [['a' => $x([1, 2, 3, 8])], fn($i) => [rope($i['a'], gfd_ints([3], [0, 5, 40]), 10000.0), rope($i['a'], gfd_ints([3], [1, 2, 3]), 500.0, 4, true)]],
    'rope_tables' => [['a' => $x([1, 2, 3, 8]), 'c' => $x([3, 4]), 's' => $x([3, 4])], fn($i) => [rope_tables($i['a'], $i['c'], $i['s'], 4), rope_tables($i['a'], $i['c'], $i['s'], 4, true)]],
    'attention' => [['q' => $x([1, 4, 3, 8]), 'k' => $x([1, 2, 5, 8]), 'v' => $x([1, 2, 5, 6])],
        fn($i) => [attention($i['q'], $i['k'], $i['v']), attention($i['q'], $i['k'], $i['v'], less(reshape(Skein\arange(0, 5), [1, 5]), reshape(Skein\arange(0, 3), [3, 1]) + 3))]],
    'attention causal' => [['q' => $x([1, 4, 3, 8]), 'k' => $x([1, 2, 5, 8]), 'v' => $x([1, 2, 5, 6])], fn($i) => [attention($i['q'], $i['k'], $i['v'], null, null, true), attention($i['q'], $i['q'], $i['q'], null, 0.5, true)]],
    'attention_kv heads' => [['q' => $x([1, 3, 4 * 8]), 'k' => $x([1, 3, 2 * 8]), 'v' => $x([1, 3, 2 * 8]), 'kc' => $x([1, 2, 9, 8]), 'vc' => $x([1, 2, 9, 8])],
        fn($i) => attention_kv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 4, 2)],
    'attention_kv positions window' => [['q' => $x([1, 3, 4 * 8]), 'k' => $x([1, 3, 2 * 8]), 'v' => $x([1, 3, 2 * 8]), 'kc' => $x([1, 9, 2, 8]), 'vc' => $x([1, 9, 2, 8])],
        fn($i) => attention_kv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 4, 2, null, 3, 'positions')],
    'gated_delta_rule' => [['q' => $x([1, 3, 2, 8]), 'k' => $x([1, 3, 2, 8]), 'v' => $x([1, 3, 4, 4]), 'g' => $x([1, 3, 4], 0.5), 'b' => $x([1, 3, 4], 0.5), 's' => $x([1, 4, 8, 4], 0.3)],
        fn($i) => gated_delta_rule($i['q'], $i['k'], $i['v'], neg(exp($i['g'])), sigmoid($i['b']), $i['s'])],
    'gated_delta_rule T=1, no l2' => [['q' => $x([1, 1, 2, 8]), 'k' => $x([1, 1, 2, 8]), 'v' => $x([1, 1, 4, 4]), 'g' => $x([1, 1, 4], 0.5), 'b' => $x([1, 1, 4], 0.5), 's' => $x([1, 4, 8, 4], 0.3)],
        fn($i) => gated_delta_rule($i['q'], $i['k'], $i['v'], neg(exp($i['g'])), sigmoid($i['b']), $i['s'], 0.3, false)],
    'attention_kv T=1' => [['q' => $x([1, 1, 2 * 8]), 'k' => $x([1, 1, 8]), 'v' => $x([1, 1, 8]), 'kc' => $x([1, 1, 6, 8]), 'vc' => $x([1, 1, 6, 8])],
        fn($i) => attention_kv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $pos, 2, 1)],
    'cross_entropy' => [['a' => $x([5, 11], 3)], fn($i) => Skein\cross_entropy($i['a'], gfd_ints([5], [0, 10, 3, 3, 7]))],
    'cross_entropy [B, T, V]: sum, none, ignore_index, one row' => [['a' => $x([2, 3, 7], 3)], fn($i) => [
        Skein\cross_entropy($i['a'], gfd_ints([2, 3], [0, -100, 6, 3, 3, -100]), 'mean', -100), Skein\cross_entropy($i['a'], gfd_ints([2, 3], [0, 1, 6, 3, 3, 2]), 'sum'),
        Skein\cross_entropy($i['a'], gfd_ints([2, 3], [0, 1, 6, 3, 3, 2]), 'none', 3), Skein\cross_entropy($i['a'][1][2], gfd_ints([], [4]))]],
    'adamw (p, g, m, v)' => [['p' => $x([6]), 'g' => $x([6]), 'm' => $x([6], 0.1), 'v' => $x([6], 0.1, 0.2)], fn($i) => Skein\adamw($i['p'], $i['g'], $i['m'], $i['v'], Buffers\Buffer::fromString(pack('e', 3.0))->view(DType::Float64, []), 0.1, 0.9, 0.99, 1e-3, 0.05)],
    'causal_conv1d' => [['a' => $x([1, 3, 6]), 's' => $x([1, 6, 3]), 'w' => $x([6, 4])], fn($i) => [...causal_conv1d($i['a'], $i['s'], $i['w']), causal_conv1d($i['a'], $i['s'], $i['w'], true)[0]]],
];
$nb = ''; for ($j = 0; $j < 8 * 64 / 2; $j++) $nb .= chr(mt_rand(0, 255));
$W = Buffers\Buffer::fromString($nb, false)->view(DType::UInt4, [8, 64]);
$cases['matmul_nbits (x; the weight frozen; Float32 inside)'] = [['a' => $x([2, 64])], fn($i) => matmul_nbits($i['a'], $W, $x([8, 2], 0.05), null, 8, 64, 32), 1e-4, 1e-2];
foreach ($cases as $name => $c) {
    $r = gfd_check($name, ...$c);
    if (!isset($results[$name]) || $results[$name] === "$name: ok") $results[$name] = $r;
}
}
echo implode("\n", $results), "\n";
--EXPECT--
reshape: ok
permute_dims: ok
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
