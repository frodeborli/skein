--TEST--
ggml: the backward and optimizer operations grad() and AdamW write (rms_norm_grad, softmax_grad, silu_grad, rope_grad, cross_entropy, cross_entropy_grad, adamw) run as ggml's kernels (require_kernels), within their contracts of the reference (Float32)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Graph, Input, Project};
use Skein\{Adamw, Cast, CrossEntropy, Mul, RmsNorm, Rope, Silu, Softmax, Sum};
mt_srand(3);
$f = fn($s, $sc = 1.0, $o = 0.0) => (new Cast(gfd_rand($s, $sc, $o), DType::Float32))->compute();
$v = ['x' => $f([1, 4, 6, 64]), 'w' => $f([64]), 'l' => $f([6, 50], 3), 'p' => $f([64]), 'g' => $f([64]), 'm' => $f([64], 0.1), 'v2' => $f([64], 0.1, 0.2)];
$i = [];
foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$h = new RmsNorm($i['x'], $i['w']);
$h = new Rope($h, gfd_ints([6], [0, 1, 2, 3, 4, 5]), 10000.0);
$y = new Mul(new Silu($h), new Softmax($h));
$loss = new Sum(new Mul($y, $f([1, 4, 6, 64]))) + new CrossEntropy($i['l'], gfd_ints([6], [1, 7, 49, 0, 3, 3]));
$gr = Skein\grad($loss, ['x' => $i['x'], 'w' => $i['w'], 'l' => $i['l']]);
[$p2, $m2, $v2] = array_values((new Adamw($i['p'], $i['g'], $i['m'], $i['v2'], (new Cast(gfd_ints([], [4]), DType::Float32))->compute(), 0.01, 0.9, 0.99, 1e-8, 0.1))->results);
$g = new Graph(['loss' => $loss] + $gr + ['p' => $p2, 'm' => $m2, 'v' => $v2]);
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
$ok = 0;   /* (one line for any number of devices) */
foreach (Skein\backends()['ggml'] as $d) {
    try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]))->compute($g, $v)); }
    catch (Throwable $e) { echo "$d: ", $e->getMessage(), "\n"; continue; }
    $bad = [];
    foreach ($want as $k => $w) {
        $sc = \max(1e-30, \max(array_map('abs', $w))); $diff = 0.0;
        foreach ($w as $e => $x) $diff = \max($diff, \abs($x - $got[$k][$e]));
        if ($diff > (str_starts_with($d, 'ggml-cpu') ? 1e-5 : 5e-3) * $sc)   /* (the GPUs' products: matmul precision 'high') */ $bad[] = sprintf('%s %.2g', $k, $diff / $sc);
    }
    if ($bad) echo preg_replace('/:\d+$/', '', $d), ': ', implode(', ', $bad), "\n"; else $ok++;
}
echo $ok === count(Skein\backends()['ggml']) ? "every device: kernels, within tolerance\n" : '';
?>
--EXPECT--
every device: kernels, within tolerance
