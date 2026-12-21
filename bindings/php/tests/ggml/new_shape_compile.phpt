--TEST--
ggml-cuda: a graph of 800 generated kernels compiled for a second shape takes well under a second (issue #7: every claim of a kernel asked the CUDA driver for the device's properties, about a millisecond, three times a new shape: 1.3 s of a new prompt length's compile on a 27B)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Tanh, Mul, RmsNorm};
$H = 384;
$x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
$outs = [];
for ($k = 0; $k < 800; $k++) {   // (a generated kernel each: the constants differ)
    $sum = new Add(new Tanh($x * (1.0 + $k * 0.001)), $r);
    $outs["y$k"] = new Add($sum, new Mul(new RmsNorm($sum, Buffer::fromString(pack('g*', ...array_fill(0, $H, 1.0 + $k * 0.001)))->view(DType::Float32, [$H]), 1e-6), 0.5));
}
$g = new Graph($outs);
$T = fn(int $t, float $f) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * $f), range(1, $t * $H))))->view(DType::Float32, [1, $t, $H]);
$in = fn(int $t) => ['x' => $T($t, 0.37), 'r' => $T($t, 0.21)];
$d = null; foreach (Skein\backends()['ggml'] as $dev) if (str_starts_with($dev, 'ggml-cuda')) { $d = $dev; break; }
$p = new Project(backend: 'ggml', options: ['device' => $d]);
$p->compute($g, $in(5));
$t0 = hrtime(true);
$p->compute($g, $in(7));
$ms = (hrtime(true) - $t0) / 1e6;   // (0.34 s; 3.3 s with a driver query for each claim)
$gen = 0; foreach ($p->stats($g)['plans'] as $pl) $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0);
echo $gen === 800 ? "kernels\n" : "only $gen generated kernels\n";
echo $ms < 1500 ? "fast\n" : sprintf("%.0f ms for a second shape\n", $ms);
?>
--EXPECT--
kernels
fast
