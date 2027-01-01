--TEST--
cast folds (compiler 4): a narrowing of an exact widening is the value itself (BFloat16 -> Float32 -> BFloat16), and a widening of a narrowing is the value itself where the value is exact in the narrow dtype (a widening from it, or movement of such values: reshape, permute, slice, concat). Not where a computation came between (x * 3 rounds). libskein's compute-dtypes pass and autocast make such pairs, each a conversion kernel. The plan's operations counted; the values those of the expression without the pair, bit for bit
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Concat, Graph, Input, Permute, Project, Reshape, Slice};
$x = new Input('x', DType::BFloat16, [4, 6]);
$w = fn($e) => new Cast($e, DType::Float32);
$n = fn($e) => new Cast($e, DType::BFloat16);
$cat = fn($v) => new Concat([new Permute($v, [1, 0]), new Slice($v, [[0, 4], [0, 4]])], 0);
$cases = [   /* name => [expression, the same without the pair, operations wanted (the input's step counted)] */
    'narrow(widen(x))' => [$n($w($x)), $x, 2],   /* (y is x: the copy an output that is an input has) */
    'widen(narrow(reshape(widen(x))))' => [$w($n(new Reshape($w($x), [6, 4]))), new Reshape($w($x), [6, 4]), 3],
    'widen(narrow(concat(permute(widen(x)), slice(widen(x)))))' => [$w($n($cat($w($x)))), $cat($w($x)), 5],
    'widen(narrow(widen(x) * 3)), kept' => [$w($n($w($x) * 3)), null, 6],
];
$x32 = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 1.37, range(0, 23))))->view(DType::Float32, [4, 6]);
$in = ['x' => (new Project(backend: 'reference'))->compute(new Graph(['b' => new Cast($x32, DType::BFloat16)]), [])[0]];
foreach ($cases as $what => [$e, $plain, $want]) {
    $g = new Graph(['y' => $e]);
    $p = new Project(backend: 'reference');
    $got = json_encode($p->compute($g, $in)[0]->toArray());
    $ops = end($p->stats($g)['plans'])['operations'];
    $same = $plain === null ? 'n/a' : ($got === json_encode((new Project(backend: 'reference'))->compute(new Graph(['y' => $plain]), $in)[0]->toArray()) ? 'the same' : 'other values');
    printf("%s: %s operations, %s\n", $what, $ops === $want ? $want : "$ops (want $want)", $same);
}
--EXPECT--
narrow(widen(x)): 2 operations, the same
widen(narrow(reshape(widen(x)))): 3 operations, the same
widen(narrow(concat(permute(widen(x)), slice(widen(x))))): 5 operations, the same
widen(narrow(widen(x) * 3)), kept: 6 operations, n/a
