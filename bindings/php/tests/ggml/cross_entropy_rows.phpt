--TEST--
ggml (widen round 7): cross_entropy and its gradient run as ggml's kernels (require_kernels) for logits of any rank (a language model's
[B, T, V]), the mean and the sum, with and without ignore_index (an ignored row: no loss, no gradient, out of the mean's count), equal to the
reference; before, the plugin took [N, V] logits, the mean and no ignore_index only, so a model's loss always ran as its decomposition over
the vocabulary (and the placement counted that decomposition's full-vocabulary values: 6.3 GB for Llama 3.2 1B's LoRA step)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{CrossEntropy, Graph, Input, Mul, Project, Reduction, Sum};
mt_srand(7);
[$B, $T, $V] = [2, 5, 37];
$targets = [3, 0, 36, -100, 7, 12, -100, 1, 30, 5];
$vals = ['l' => (new Skein\Cast(gfd_rand([$B, $T, $V], 2.0), DType::Float32))->compute(), 't' => gfd_ints([$B, $T], $targets)];
$l = new Input('l', DType::Float32, [$B, $T, $V]);
$t = new Input('t', DType::Int64, [$B, $T]);
$lines = [];
foreach ([['mean', Reduction::Mean, null], ['sum', Reduction::Sum, null], ['mean, ignore_index', Reduction::Mean, -100], ['sum, ignore_index', Reduction::Sum, -100]] as [$name, $red, $ig]) {
    $in = $ig === null ? ['l' => $vals['l'], 't' => gfd_ints([$B, $T], array_map(fn($x) => $x < 0 ? 2 : $x, $targets))] : $vals;
    $loss = new CrossEntropy($l, $t, $red, $ig);
    $g = new Graph(['loss' => $loss, 'dl' => Skein\grad(new Mul($loss, 1.5), [$l])[0]]);
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
    $ok = 0; $n = 0;
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $n++;
        try { $got = array_map(fn($x) => gfd_flat($x->buffer->device->hostAccessible ? $x : $x->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]))->compute($g, $in)); }
        catch (Throwable $e) { $lines[] = "$name, $d: " . substr($e->getMessage(), 0, 200); continue; }
        $bad = [];
        foreach ($want as $k => $w) {
            $sc = max(1e-30, max(array_map('abs', $w))); $diff = 0.0;
            foreach ($w as $e => $x) $diff = max($diff, abs($x - $got[$k][$e]));
            if ($diff > 1e-5 * $sc) $bad[] = sprintf('%s %.2g', $k, $diff / $sc);
        }
        if ($bad) $lines[] = "$name, $d: " . implode(', ', $bad); else $ok++;
    }
    $lines[] = "$name: " . ($ok === $n ? 'every device as the reference' : "$ok of $n devices");
}
echo implode("\n", $lines), "\n";
?>
--EXPECT--
mean: every device as the reference
sum: every device as the reference
mean, ignore_index: every device as the reference
sum, ignore_index: every device as the reference
