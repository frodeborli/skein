--TEST--
ggml (widen round 7): cross_entropy and its gradient as the plugin's kernels on ggml-cuda (vision.cu: from the targets as they are, no one-hot
labels), logits in Float32 and BFloat16, the mean and the sum, ignore_index: within the reference (1e-5) and the ggml path (cross_entropy_kernel=off: 1e-3, its sums are rounded otherwise),
the same bits on every run
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Cast, CrossEntropy, Graph, Input, Mul, Project, Reduction};
mt_srand(9);
[$B, $T, $V] = [2, 3, 5003];
$targets = [5002, 0, -100, 77, 4096, 1];
$host = fn($x) => gfd_flat($x->buffer->device->hostAccessible ? $x : $x->to(Buffers\CpuDevice::get()));
$lv = (new Cast(gfd_rand([$B, $T, $V], 4.0), DType::Float32))->compute();
foreach ([DType::Float32, DType::BFloat16] as $dt) {
    foreach ([['mean', Reduction::Mean], ['sum', Reduction::Sum]] as [$name, $red]) {
        $l = new Input('l', DType::Float32, [$B, $T, $V]);
        $lt = $dt === DType::Float32 ? $l : new Cast($l, $dt);
        $loss = new CrossEntropy($lt, new Input('t', DType::Int64, [$B, $T]), $red, -100);
        $g = new Graph(['loss' => $loss, 'dl' => Skein\grad(new Mul($loss, 1.5), [$l])[0]]);
        $in = ['l' => $lv, 't' => gfd_ints([$B, $T], $targets)];
        $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'require_kernels' => true]);
        $got = array_map($host, $p->compute($g, $in));
        $again = array_map($host, $p->compute($g, $in));
        $own = ($p->stats($g)['plans'][0]['backend_info']['own_nodes'] ?? 0) >= 2;
        $off = array_map($host, (new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'require_kernels' => true, 'cross_entropy_kernel' => 'off']))->compute($g, $in));
        $bad = [];
        foreach ($want as $k => $w) {
            $sc = max(1e-30, max(array_map('abs', $w))); $dr = $dd = 0.0;
            foreach ($w as $e => $x) { $dr = max($dr, abs($x - $got[$k][$e])); $dd = max($dd, abs($off[$k][$e] - $got[$k][$e])); }
            if (!($dr <= 1e-5 * $sc)) $bad[] = sprintf('%s from the reference %.2g', $k, $dr / $sc);
            if (!($dd <= 1e-3 * $sc)) $bad[] = sprintf('%s from ggml\'s %.2g', $k, $dd / $sc);
        }
        echo "{$dt->name} $name: ", $own ? 'own kernels' : 'not own', $got === $again ? '' : ', different bits', $bad ? ': ' . implode(', ', $bad) : ', within the reference and ggml\'s', "\n";
    }
}
?>
--EXPECT--
Float32 mean: own kernels, within the reference and ggml's
Float32 sum: own kernels, within the reference and ggml's
BFloat16 mean: own kernels, within the reference and ggml's
BFloat16 sum: own kernels, within the reference and ggml's
