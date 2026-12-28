--TEST--
ggml-cuda (compiler 4): attention of a fused qkv product's slices, each split into heads ([B, rows, 3 H D] sliced, reshaped to [B, rows, H, D], permuted to heads first; a GPT's or the chess model's attention), the result joined back, with the gradient of qkv: flash attention and the fused backward read the slices where they lie, v is scaled where it lies, and the gradients are written in the model's layout (copies per layer: three in the forward, six in the backward before; now no copy of a view), the same bits as the run with copies, within the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Reshape, Slice, Sum, Transpose};
mt_srand(12);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
// [D, causal, H, T]
foreach ([[64, true, 4, 130], [64, false, 2, 70]] as [$D, $causal, $H, $T]) {
    $w = $H * $D;
    $v = ['qkv' => $f([2, $T, 3 * $w]), 'r' => $f([2, $T, $w])];
    $qkv = new Input('qkv', DType::Float32, [2, $T, 3 * $w]);
    $r = new Input('r', DType::Float32, [2, $T, $w]);
    $head = fn(int $j) => new Transpose(new Reshape(new Slice($qkv, [[0, 2], [0, $T], [$j * $w, ($j + 1) * $w]]), [2, $T, $H, $D]), 1, 2);
    $o = new Reshape(new Transpose(new Attention($head(0), $head(1), $head(2), null, null, $causal), 1, 2), [2, $T, $w]);
    $g = new Graph(['y' => $o] + Skein\grad(new Sum(new Mul($o, $r)), ['dqkv' => $qkv]));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    $run = function (bool $copies) use ($g, $v, $host) {
        foreach (['SKEIN_GGML_NO_ATTN_VIEWS', 'SKEIN_GGML_NO_ATTN_GRAD_VIEWS'] as $e) putenv($copies ? "$e=1" : $e);
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
        $res = array_map($host, $p->compute($g, $v));
        return [$res, $p->stats($g)['plans'][0]['backend_info']['view_copies'] ?? -1];
    };
    [$got, $nodes] = $run(false);
    [$copied, $nodes_copied] = $run(true);
    $run(false);
    $bad = [];
    foreach ($want as $k => $wv) {
        $sc = max(1e-30, max(array_map('abs', $wv))); $dr = 0.0;
        foreach ($wv as $e => $x) $dr = max($dr, abs($x - $got[$k][$e]));
        if (!($dr <= 5e-3 * $sc)) $bad[] = sprintf('result %s from the reference %.2g', $k, $dr / $sc);
    }
    if ($got !== $copied) $bad[] = 'not the bits of the copies\' run';
    if (!($nodes === 0 && $nodes < $nodes_copied)) $bad[] = "$nodes copies of views, with the copies $nodes_copied";
    echo "D=$D causal=" . (int)$causal . " H=$H T=$T: ", $bad ? implode(', ', $bad) : 'no copies of views, the same bits, within the reference', "\n";
}
?>
--EXPECT--
D=64 causal=1 H=4 T=130: no copies of views, the same bits, within the reference
D=64 causal=0 H=2 T=70: no copies of views, the same bits, within the reference
