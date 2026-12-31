--TEST--
ggml-cuda (compiler 4): a generated reduction over a permuted layout runs as sub-rows, as over a contiguous one: a per-head norm's gradient over [batch, tokens, heads, head_dim], its dy permuted from [batch, heads, tokens, head_dim] (Qwen3's q and k norms). Sub-rows were one axis after the row's, and no permute at all: the kernel ran 4 rows of 1M elements, a thread a norm in turn (in a run, inputs on the device: 413 us against 188 for the same rows laid out [batch * tokens * heads, head_dim]). Here the permuted gradient and the same one over rows laid out [batch * tokens * heads, head_dim]: the reference's values, the permuted within 1.5 times the other's time (412 against 188 us before, 224 against 190 after)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Cast, Graph, Input, Permute, RmsNormGrad};
[$B, $T, $H, $hd] = [4, 512, 16, 128];
$dev = new Skein\ggml\Device('ggml-cuda:0');
$w = new Input('w', DType::Float32, [$hd]);
$time = [];
/* (the permuted gradient over [batch, tokens, heads, head_dim], and the same one over its rows laid out [batch * tokens * heads, head_dim]) */
foreach (['permuted' => [[$B, $H, $T, $hd], [$B, $T, $H, $hd]], 'contiguous' => [[$B * $T * $H, $hd], [$B * $T * $H, $hd]]] as $what => [$ds, $xs]) {
    $dy = new Input('dy', DType::BFloat16, $ds);
    $x = new Input('x', DType::BFloat16, $xs);
    $n = new RmsNormGrad(new Cast($what === 'permuted' ? new Permute($dy, [0, 2, 1, 3]) : $dy, DType::Float32), new Cast($x, DType::Float32), $w);
    $g = new Graph(['dx' => new Cast($n->dx, DType::BFloat16), 'dw' => $n->dw]);
    $in = ['dy' => vis_rand($ds, 1.0, DType::BFloat16), 'x' => vis_rand($xs, 1.0, DType::BFloat16), 'w' => vis_rand([$hd], 1.0, null, 1.0)];
    $want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
    $on = array_map(fn($t) => $t->to($dev), $in);   /* (inputs on the device: the run alone is timed) */
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, $on)[0];
    $got = vis_flat($got->buffer->device->hostAccessible ? $got : $got->to(CpuDevice::get()));
    $scale = max(array_map('abs', $want)); $worst = 0.0;
    foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
    $best = INF;
    for ($i = 0; $i < 30; $i++) { $t0 = hrtime(true); $p->compute($g, $on); $best = min($best, hrtime(true) - $t0); }
    $time[$what] = $best;
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%s: %.1f us)\n", $what, $best / 1e3);
    printf("%s: %s\n", $what, $worst <= 1e-2 ? "the reference's values" : sprintf('%.3g of the largest off%s', $worst, vis_seed()));   /* (BFloat16: 2^-8) */
}
$r = $time['permuted'] / $time['contiguous'];
echo "the permuted one within 1.5 times the contiguous one's time: ", $r < 1.5 ? 'yes' : sprintf('no (%.1f times)', $r), "\n";
?>
--EXPECT--
permuted: the reference's values
contiguous: the reference's values
the permuted one within 1.5 times the contiguous one's time: yes
