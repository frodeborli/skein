--TEST--
ggml (widen round 6): a chain of element-wise operations on BFloat16 values keeps Float32 between its steps under fused kernels (prefer 'speed':
the result is the chain computed in Float32 and rounded once, as a fused kernel's), and rounds after every step as the reference does where
fused kernels are off (prefer 'accuracy'); on every ggml device. Float16 rounds after every step either way: ggml computes its element-wise
operations in Float16 itself (no conversions there and back to save)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input, Mul, Add};
$round = fn(array $v, DType $dt) => T($dt, [count($v)], $v)->toArray();   /* each value rounded to the dtype (Buffers' conversion: to nearest even) */
$zip = fn(callable $f, array ...$xs) => array_map($f, ...$xs);
$n = 257;
$targets = [];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets[] = $d;
$bad = [];
foreach ([DType::BFloat16, DType::Float16] as $dt) {
    $mk = fn(int $s) => $round(array_map(fn($i) => 1.0 + (($i * $s) % 97) / 97.0 * 0.99, range(0, $n - 1)), $dt);
    [$xv, $av, $bv, $cv] = [$mk(13), $mk(29), $mk(41), $mk(53)];
    $in = fn($k) => new Input($k, $dt, [$n]);
    $g = new Graph(['y' => new Mul(new Add(new Mul($in('x'), $in('a')), $in('b')), $in('c'))]);
    $vals = ['x' => T($dt, [$n], $xv), 'a' => T($dt, [$n], $av), 'b' => T($dt, [$n], $bv), 'c' => T($dt, [$n], $cv)];
    $F = DType::Float32;
    $fused = $round($round($zip(fn($p, $c) => $p * $c, $round($zip(fn($p, $b) => $p + $b, $round($zip(fn($x, $a) => $x * $a, $xv, $av), $F), $bv), $F), $cv), $F), $dt);
    $steps = $round($zip(fn($p, $c) => $p * $c, $round($zip(fn($p, $b) => $p + $b, $round($zip(fn($x, $a) => $x * $a, $xv, $av), $dt), $bv), $dt), $cv), $dt);
    if ($fused === $steps) $bad[] = "{$dt->name}: the values do not tell rounding once from rounding at every step";
    $ref = (new Skein\Project(backend: 'reference'))->compute($g, $vals)[0]->toArray();
    if ($ref !== $steps) $bad[] = "{$dt->name}: the reference does not round at every step";
    foreach ($targets as $d) {
        foreach (['speed' => $dt === DType::BFloat16 ? $fused : $steps, 'accuracy' => $steps] as $prefer => $want) {
            $t = (new Skein\Project(backend: 'ggml', options: ['device' => $d], prefer: $prefer))->compute($g, $vals)[0];
            $got = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
            if ($got !== $want) $bad[] = "$d {$dt->name} prefer $prefer: " . count(array_diff_assoc($got, $want)) . " of $n differ";
        }
    }
}
echo $bad ? implode("\n", $bad) : 'every device as the contract says', "\n";
?>
--EXPECT--
every device as the contract says
