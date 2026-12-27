--TEST--
ggml (0.1.0-beta2): graphs that crashed or ran wrong on a ggml device run as the reference backend does, or are declined: an index made of a constant (the support check read past a step of no operands: a segfault), a permute of a dequantised weight (a view past its memory: a ggml assert), operations of an operand of no elements (pad, scatter_add, update_slice: SIGFPE on ggml-cpu), a graph whose output is a constant (the default project's fallback through placement: "output 0 of the program was not produced")
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Arange, Cast, Graph, Input, MatMul, Mul, Pad, Permute, Project, Quantized, ScatterAdd, ShapeOf, Sum, UpdateSlice};
$x = new Input('x', DType::Float32, [null, 3]);
$x2 = new Input('x2', DType::Float32, [2, 32]);
$blk = pack('v', 0x3800) . str_repeat(chr(2), 32);   /* q8_0: a Float16 scale (0.5), then 32 Int8 (2): every value 1.0 */
$W = new Quantized(Buffer::fromString($blk . $blk)->view(DType::UInt8, [68]), 'q8_0', [2, 32]);
$cases = [
    'an arange of shape_of(x)[0]' => [new Arange((new ShapeOf($x))[0]), new Mul(new ShapeOf($x), 2)],
    'a product with a permuted dequantised weight' => [new Sum(new MatMul($x2, new Permute(new Cast($W, DType::Float32), [1, 0])))],
    'a pad of no elements' => [new Pad(T(DType::Int8, [0]), [[2, 1]], 7)],
    'a scatter_add of no updates' => [new ScatterAdd(T(DType::Float32, [3, 2], [1, 2, 3, 4, 5, 6]), T(DType::Int64, [0]), T(DType::Float32, [0, 2]))],
    'an update_slice of no values' => [new UpdateSlice(T(DType::Float32, [2, 2], [1, 2, 3, 4]), T(DType::Float32, [0, 2]), [1, 0])],
];
$in = ['x' => T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6]), 'x2' => T(DType::Float32, [2, 32], range(1, 64))];
$ref = new Project(backend: 'reference');
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    foreach ($cases as $what => $outs) {
        $g = new Graph($outs);
        $want = array_map('S', $ref->compute($g, array_intersect_key($in, $g->inputs)));
        try {
            $got = array_map('S', $p->compute($g, array_intersect_key($in, $g->inputs)));
            $r = $got === $want ? 'as the reference' : 'DIFFERENT: ' . implode(' ', $got) . ' (the reference: ' . implode(' ', $want) . ')';
        } catch (Error $e) {   /* (declined: placement runs it elsewhere: an unsupported operation, Error with libskein's status as its code, not a ValueError) */
            $declined = !$e instanceof ValueError && $e->getCode() === Skein\E_UNSUPPORTED && str_contains($e->getMessage(), 'cannot run this graph');
            $r = $declined ? 'as the reference' : get_class($e) . ' (code ' . $e->getCode() . '): ' . $e->getMessage();
        }
        echo "$name: $what: $r\n";
    }
}
// the default project: a graph whose output is a constant (its device declines it: the CPU device, then the reference backend)
$u = new Input('u');
echo S((new Skein\Add($u, 1))->withInputs(['u' => 4])->compute()), ' ', S($u->withInputs(['u' => 4])->compute()), "\n";
?>
--EXPECTREGEX--
((ggml-[a-z]+:\d+: [a-z_\[\]\(\)0-9 ]+: as the reference\n)+)+Int645 Int644
