--TEST--
ggml (widen round 7): rope and its gradient of a batch whose sequences share their positions (x [B, H, T, D], positions [T]: a training step's
heads) run as ggml's ROPE and ROPE_BACK (require_kernels), within the reference. Before, the plugin claimed them only for B 1, so a batch ran
each as its 14-operation decomposition (and placement counted it so)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Arange, Cast, Graph, Input, Mul, Project, Rope, Sum};
mt_srand(11);
$f = fn($s) => (new Cast(gfd_rand($s), DType::Float32))->compute();
$v = ['x' => $f([3, 2, 5, 8]), 'r' => $f([3, 2, 5, 8])];
$x = new Input('x', DType::Float32, [3, 2, 5, 8]);
$y = new Rope($x, new Arange(0, 5, 1, DType::Int64), 10000.0);
$g = new Graph(['y' => $y] + Skein\grad(new Sum(new Mul($y, new Input('r', DType::Float32, [3, 2, 5, 8]))), ['dx' => $x]));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    try { $got = (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]))->compute($g, $v); }
    catch (Throwable $e) { echo preg_replace('/:\d+$/', '', $d), ': ', substr($e->getMessage(), 0, 200), "\n"; continue; }
    $bad = [];
    foreach ($want as $k => $w) {
        $h = gfd_flat($got[$k]->buffer->device->hostAccessible ? $got[$k] : $got[$k]->to(Buffers\CpuDevice::get()));
        $diff = 0.0;
        foreach ($w as $e => $z) $diff = max($diff, abs($z - $h[$e]));
        if (!($diff <= 1e-5)) $bad[] = sprintf('%s %.2g', $k, $diff);
    }
    if ($bad) echo preg_replace('/:\d+$/', '', $d), ': ', implode(', ', $bad), "\n";
}
echo "done\n";
?>
--EXPECT--
done
