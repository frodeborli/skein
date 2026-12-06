--TEST--
ggml (widen round 6): permutes of 4-dimensional values that are transposes of two blocks of axes (the last two swapped under two batch axes,
the first axis moved last, the last first; ggml-cuda copies them with its tiled transpose kernel through a 3-dimensional view) and ones that
are not, made contiguous by the next operation, exactly as the reference does, in Float32, Float16, BFloat16 and Int32
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input, Permute, Add, Cast};
$shape = [3, 5, 37, 33];
$n = array_product($shape);
$perms = [[0, 1, 3, 2], [1, 2, 3, 0], [3, 0, 1, 2], [0, 2, 1, 3], [2, 3, 0, 1], [3, 2, 1, 0], [1, 0, 3, 2]];
$targets = [];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets[] = $d;
$ref = new Skein\Project(backend: 'reference');
$bad = [];
foreach ([DType::Float32, DType::Float16, DType::BFloat16, DType::Int32] as $dt) {
    $vals = array_map(fn($i) => $dt === DType::Int32 ? ($i * 7919) % 100003 - 50000 : (($i * 37) % 509 - 254) * 0.125, range(0, $n - 1));
    $x = new Input('x', $dt, $shape);
    $outs = [];
    $z = new Cast(new Input('z', DType::Float32, []), $dt);
    foreach ($perms as $k => $p) $outs["p$k"] = $dt === DType::Int32 ? new Cast(new Permute($x, $p), DType::Float32) : new Add(new Permute($x, $p), $z);   /* (a reader that needs it contiguous) */
    $g = new Graph($outs);
    $in = array_intersect_key(['x' => T($dt, $shape, $vals), 'z' => T(DType::Float32, [], [0.0])], $g->inputs);
    $want = array_map(fn($t) => $t->toArray(), $ref->compute($g, $in));
    foreach ($targets as $d) {
        $got = (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in);
        foreach ($got as $k => $t) {
            $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
            if ($a !== $want[$k]) $bad[] = "$d {$dt->name} output $k";
        }
    }
}
echo $bad ? implode("\n", $bad) : 'every permute as the reference', "\n";
?>
--EXPECT--
every permute as the reference
