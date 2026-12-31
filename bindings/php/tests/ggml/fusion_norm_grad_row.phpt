--TEST--
ggml-cuda (compiler 4): the row result of a norm's gradient (rms_norm_grad's dx) is a member of a generated kernel, its operation computed inside the kernel from its operands; the weight's gradient (a sum over the rows) stays the backend's. A result of a node of several results was never a member: Qwen3's backward norms each ran as the widenings of dy and x, ggml's RMS_NORM_BACK, the residual add and the narrowing (five launches a norm), where torch.compile makes one kernel. Here dx + r narrowed to BFloat16, alone and with dw read: one kernel each time, the norm's operation gone where only dx is read, the reference's values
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
use Buffers\DType;
use Skein\{Add, Cast, Graph, Input, RmsNormGrad};
$S = [4, 64, 256];
$x = new Input('x', DType::BFloat16, $S); $dy = new Input('dy', DType::BFloat16, $S); $r = new Input('r', DType::Float32, $S); $w = new Input('w', DType::Float32, [256]);
$n = new RmsNormGrad(new Cast($dy, DType::Float32), new Cast($x, DType::Float32), $w);
$in = ['x' => vis_rand($S, 1.0, DType::BFloat16), 'dy' => vis_rand($S, 1.0, DType::BFloat16), 'r' => vis_rand($S), 'w' => vis_rand([256], 1.0, null, 1.0)];
$dwOnly = 0;
foreach (['dw alone' => ['dw' => $n->dw], 'dx alone' => ['dx' => new Cast(new Add($n->dx, $r), DType::BFloat16)], 'dx and dw' => ['dx' => new Cast(new Add($n->dx, $r), DType::BFloat16), 'dw' => $n->dw]] as $what => $outs) {
    $g = new Graph($outs);
    $want = array_map('vis_flat', (new Skein\Project(backend: 'reference'))->compute($g, array_intersect_key($in, $g->inputs)));
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = array_map('vis_flat', $p->compute($g, array_intersect_key($in, $g->inputs)));
    $bad = 0;
    foreach ($want as $k => $wv) {
        $scale = max(array_map('abs', $wv)); $worst = 0.0;
        foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
        if ($worst > 1e-2) { $bad++; printf("output %d: %.3g of the largest%s\n", $k, $worst, vis_seed()); }   /* (BFloat16: 2^-8) */
    }
    $info = $p->plan($g)['plans'][0]['info'];
    $other = $info['computing_nodes'] - $info['gen_kernels'];
    if ($what === 'dw alone') { $dwOnly = $other; printf("%s: %s\n", $what, $bad ? "$bad outputs off" : "the reference's values"); continue; }
    printf("%s: %s, %d generated kernel%s, other nodes computing: %s\n", $what, $bad ? "$bad outputs off" : "the reference's values", $info['gen_kernels'], $info['gen_kernels'] == 1 ? '' : 's',
        $other === 0 ? 'none' : ($other <= $dwOnly ? "no more than dw's alone" : "$other (dw alone: $dwOnly)"));
}
?>
--EXPECT--
dw alone: the reference's values
dx alone: the reference's values, 1 generated kernel, other nodes computing: none
dx and dw: the reference's values, 1 generated kernel, other nodes computing: no more than dw's alone
