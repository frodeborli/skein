--TEST--
ggml-cuda (compiler 4, item ii): fusion's cost model times a kernel once a key (backend, device, builds, row bucket, its source), however many steps share it: a graph of 8 layers alike, 9 generated kernels of 3 sources, makes 3 measurements. While another run is live (a fiber's run waiting on the device) nothing is timed: the groups are formed unmeasured and their 3 keys wait (explain(): "waiting"), once each; the compile thread times them when no run runs. Before: under load each was timed, thrown away and timed again at the next step with the same key, 360 times one kernel in one formation of the 35B
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip runs in the serial pass: its measurements need the device free of other processes (in a -j8 run one failed for want of memory, measured 5 of 6)'); if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, MatMul, Mul, Sigmoid, Softmax, Tanh};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$layers = function (int $H, int $T) use ($T32) {   // 8 layers alike: x -> tanh(x) + r, a product, softmax(u * sigmoid(1.702 u)): the same two groups in each
    $x = new Input('x', DType::Float32, [1, $T, $H]); $r = new Input('r', DType::Float32, [1, $T, $H]);
    $h = $x;
    for ($l = 0; $l < 8; $l++) {
        $w = $T32(array_map(fn($i) => sin($i * 0.37 + $l) / 8, range(0, $H * $H - 1)), [$H, $H]);
        $u = new MatMul(new Add(new Tanh($h), $r), $w);
        $h = new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1);   // (the groups of fusion_cost_model.phpt)
    }
    $in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [1, $T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [1, $T, $H])];
    return [new Graph(['y' => $h]), $in];
};
$counts = function (Project $p) { return preg_match('/(\d+) measured, (\d+) waiting/', $p->explain(), $m) ? [(int)$m[1], (int)$m[2]] : [0, 0]; };

// quiet: 3 measurements for the 9 kernels
$dir = sys_get_temp_dir() . '/skein-once-' . getmypid(); @mkdir($dir); putenv("SKEIN_CACHE_DIR=$dir");
$p = new Project(backend: 'ggml', options: ['device' => $cuda]);
[$g, $in] = $layers(64, 3);
$p->compute($g, $in);
echo "quiet: ", json_encode($counts($p)), " (measured, waiting)\n";

// under load: another shape class (a new key each), formed while a fiber's run is live
[$g2, $in2] = $layers(128, 5);
$big = new Graph(['z' => new MatMul(new Input('a', DType::Float32, [2048, 2048]), new Input('b', DType::Float32, [2048, 2048]))]);
$a = Buffer::fromString(str_repeat(pack('g', 0.5), 2048 * 2048))->view(DType::Float32, [2048, 2048]);
$p->compute($big, ['a' => $a, 'b' => $a]);   // (compiled here: in the fiber below it only runs)
Skein\setup_async(fn($s) => Fiber::suspend($s));
$f = new Fiber(fn() => $p->compute($big, ['a' => $a, 'b' => $a]));
$s = $f->start();
$live = !$f->isTerminated();
$p->compute($g2, $in2);   // (not in a fiber: on this thread, while the fiber's run is live)
$under = $counts($p);
while (!$f->isTerminated()) { $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 10); $s = $f->resume(); }
Skein\reset_async();
echo "under load (a run live: ", $live ? 'yes' : 'no', "): ", json_encode($under), "\n";
for ($t = 0; $t < 20000 && $counts($p)[1] > 0; $t++) usleep(1000);   // (the compile thread times them when no run runs; polled every ms: the one being timed counts as waiting until it is counted as measured)
echo "then, with no run: ", json_encode($counts($p)), "\n";
exec('rm -rf ' . escapeshellarg($dir));
?>
--EXPECT--
quiet: [3,0] (measured, waiting)
under load (a run live: yes): [3,3]
then, with no run: [6,0]
