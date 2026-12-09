--TEST--
ggml-cuda, ternary round 10: views of a product's rows are read where they are, not copied first. A batched decode step of the 27B (8 rows) had 448 copy nodes (cudaMemcpy2D in its CUDA graph, 1.3 to 2.1 us each: 0.72 ms of the 0.85 ms between its kernels), each laying out a view of a joined product's or the convolution's rows for its reader: the GLU (its operands as [n, rows] views), unary operations (ggml-cuda's read any strides), a slice of a view (a view of the view, not of a copy), the slot convolution and the gated delta rule (the plugin's kernels take the rows' stride; L2_NORM reads strided rows). Each case gives the values of the same graph with the views made contiguous first (Contiguous), to rounding (fusion groups the two graphs differently: an rms_norm in a generated kernel sums its row in another order than ggml's, 2e-7 relative), and has no copy of a view left (backend_info view_copies)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{CausalConv1d, Concat, Contiguous, Exp, GatedDeltaRule, MatMul, Neg, Reshape, RmsNorm, SetRows, Sigmoid, Silu, Slice, Take};
$B = 8; $S = 8;
mt_srand(5);
$bytes = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
$dev = new Skein\ggml\Device('ggml-cuda:0');
$slots = Buffer::fromString(pack('q*', 3, 1, 0, 7, 2, 5, 4, 6))->view(DType::Int64, [$B]);
$cols = fn($x, int $a, int $b) => new Slice($x, [[null, null], [null, null], [$a, $b]]);
/* name => [inputs, fn(the views, as they are or made contiguous by $c) => outputs, a pool written in place (its name) or null] */
$N = 384; $K = 256;
$cases = [
    'glu of a product\'s two halves' => [['x' => nop_rand([$B, 1, $K]), 'w' => nop_rand([$K, 2 * $N], 0.1)],
        fn($i, $c) => ['y' => new Silu($c($cols(new MatMul($i['x'], $i['w']), 0, $N))) * $c($cols(new MatMul($i['x'], $i['w']), $N, 2 * $N))], null],
    'sigmoid of a slice, rms_norm of a slice of a slice' => [['x' => nop_rand([$B, 1, $K]), 'w' => nop_rand([$K, 2 * $N], 0.1), 'n' => nop_rand([$N / 2])],
        fn($i, $c) => ['s' => new Sigmoid($c($cols(new MatMul($i['x'], $i['w']), $N, 2 * $N))),
            'r' => new RmsNorm($c($cols($c($cols(new MatMul($i['x'], $i['w']), 0, $N)), 0, $N / 2)), $i['n'], 1e-6)], null],
    'slot convolution of a view' => [['x' => nop_rand([$B, 1, 512]), 'w' => nop_rand([384, 4]), 'pool' => nop_rand([$S, 384, 3], 0.7)],
        function ($i, $c) use ($cols) {
            [$y, $sn] = array_values((new CausalConv1d($c($cols($i['x'], 64, 448)), new Take($i['pool'], $i['slots'], 0), $i['w'], true))->results);
            return ['y' => $y, 'pool' => new SetRows($i['pool'], $i['slots'], $sn)];
        }, 'pool'],
    'gated delta rule of views' => [['qkv' => nop_rand([$B, 1, 3 * 16 * 128]), 'g' => nop_rand([$B, 1, 16], 0.5), 'b' => nop_rand([$B, 1, 16], 0.5), 'pool' => nop_rand([$S, 16, 128, 128], 0.3)],
        function ($i, $c) use ($cols, $B) {
            [$q, $k, $v] = array_map(fn($j) => new Reshape($c($cols($i['qkv'], $j * 2048, ($j + 1) * 2048)), [$B, 1, 16, 128]), [0, 1, 2]);
            [$o, $sn] = array_values((new GatedDeltaRule($q, $k, $v, new Neg(new Exp($i['g'])), new Sigmoid($i['b']), new Take($i['pool'], $i['slots'], 0)))->results);
            return ['o' => $o, 'pool' => new SetRows($i['pool'], $i['slots'], $sn)];
        }, 'pool'],
    'gated delta rule of views, key heads tiled' => [['qkv' => nop_rand([$B, 1, 2 * 4 * 128 + 12 * 128]), 'g' => nop_rand([$B, 1, 12], 0.5), 'b' => nop_rand([$B, 1, 12], 0.5), 'pool' => nop_rand([$S, 12, 128, 128], 0.3)],
        function ($i, $c) use ($cols, $B) {   // (q and k each 3 copies of 4 heads along the heads, as Qwen3.5's GGUF files have them)
            [$q, $k] = array_map(fn($j) => new Reshape($c($cols($i['qkv'], $j * 512, ($j + 1) * 512)), [$B, 1, 4, 128]), [0, 1]);
            [$q, $k] = array_map(fn($x) => new Concat([$x, $x, $x], 2), [$q, $k]);
            $v = new Reshape($c($cols($i['qkv'], 1024, 1024 + 12 * 128)), [$B, 1, 12, 128]);
            [$o, $sn] = array_values((new GatedDeltaRule($q, $k, $v, new Neg(new Exp($i['g'])), new Sigmoid($i['b']), new Take($i['pool'], $i['slots'], 0)))->results);
            return ['o' => $o, 'pool' => new SetRows($i['pool'], $i['slots'], $sn)];
        }, 'pool'],
];
foreach ($cases as $what => [$in, $make, $pool]) {
    $got = $info = [];
    foreach (['views' => fn($e) => $e, 'contiguous' => fn($e) => new Contiguous($e)] as $mode => $c) {
        $I = [];
        foreach ($in as $name => $t) $I[$name] = new Input($name, DType::Float32, $t->shape->toArray());
        $I['slots'] = new Input('slots', DType::Int64, [$B]);
        $g = new Graph($make($I, $c));
        $args = $in + ($pool ? ['slots' => $slots, $pool => $in[$pool]->to($dev)] : []);   /* (a pool written in place: a fresh copy each time) */
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
        $got[$mode] = array_map($bytes, $p->compute($g, $args));
        $info[$mode] = $p->stats($g)['plans'][0]['backend_info']['view_copies'];
    }
    $same = array_keys($got['views']) === array_keys($got['contiguous']);
    foreach ($got['views'] as $k => $v) {   /* (float outputs; the same to rounding: a generated kernel's sums are in another order than ggml's) */
        $a = unpack('g*', $v); $b = unpack('g*', $got['contiguous'][$k] ?? '');
        $same = $same && count($a) === count($b);
        foreach ($a as $i => $x) if (isset($b[$i]) && abs($x - $b[$i]) > 1e-5 * max(1.0, abs($b[$i]))) $same = false;
    }
    printf("%s: %s, copies of views %d (made contiguous first: %d)\n", $what, $same ? 'the same values' : 'OTHER VALUES', $info['views'], $info['contiguous']);
}
?>
--EXPECTF--
glu of a product's two halves: the same values, copies of views 0 (made contiguous first: %d)
sigmoid of a slice, rms_norm of a slice of a slice: the same values, copies of views 0 (made contiguous first: %d)
slot convolution of a view: the same values, copies of views 0 (made contiguous first: %d)
gated delta rule of views: the same values, copies of views 0 (made contiguous first: %d)
gated delta rule of views, key heads tiled: the same values, copies of views 0 (made contiguous first: %d)
