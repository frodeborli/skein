--TEST--
ggml (compiler round 4): a plan at a bound (rows named, up to 64) whose generated kernels read a slice of the rows' values computes, at counts other than the typical one, what the reference does: a slice along rows known only when it runs reads from the start of its rows. Before, the kernel's first row was taken from slice_range() at a size of -1 (the start clamped to it), so the kernel read the row before its own, past the operand at the first row: Qwen4-35B-A3B's gate (a slice of the product of in_proj_b and in_proj_a, through softplus) in a slot pool's prompt plan stopped on an illegal memory access at 64 tokens. A slice of some of the rows (from the second, or the last two) is no kernel's along rows known only when they run
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Exp, Graph, Input, Project, Slice, Softplus, Tanh};
$x = new Input('x', DType::Float32, ['n', 64]);
$g = (new Graph([
    'a' => new Softplus(new Slice($x, [[null, null], [32, 64]]) + 0.25) * -2.0,   /* (all the rows, some of the columns: the gate's) */
    'b' => new Softplus(new Slice($x, [[1, null], [0, 32]]) * 3.0) + 1.0,         /* (from the second row) */
    'c' => new Softplus(new Slice($x, [[-2, null], [null, null]])) * 0.5,          /* (the last two rows) */
]))->withDimensions(['n' => [1, 16, 64]]);
$in = fn(int $n) => ['x' => Buffer::fromString(pack('f*', ...array_map(fn($i) => (($i * 37) % 101) / 101.0 - 0.5, range(0, $n * 64 - 1))))->view(DType::Float32, [$n, 64])];
$ref = new Project(backend: 'reference');
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $bad = [];
    foreach ([16, 3, 40, 64, 2] as $n) {
        $want = array_map(fn($t) => array_merge(...$t->toArray()), $ref->compute($g, $in($n)));
        $got = array_map(fn($t) => array_merge(...$t->to(Buffers\CpuDevice::get())->toArray()), $p->compute($g, $in($n)));
        foreach ($want as $k => $w) if (count($w) !== count($got[$k]) || max(array_map(fn($a, $b) => abs($a - $b), $w, $got[$k])) > 1e-4) $bad[] = "$k at $n";
    }
    echo "$d: ", $bad ? 'not as the reference: ' . implode(', ', $bad) : 'as the reference at 16, 3, 40, 64 and 2 rows', "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: as the reference at 16, 3, 40, 64 and 2 rows\n?)+
