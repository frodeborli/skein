--TEST--
ggml-cuda (widen round 14): attention in a model's layout, q, k and v [B, rows, heads, D] permuted to heads first and the result permuted back (a transformer's split into heads and their join), with its gradients: flash attention reads the permutes where they are and gives its result as a view, the fused backward reads q, k, v and dy where they are and writes dq, dk and dv in the model's layout. Fewer nodes than with the copies (SKEIN_GGML_NO_ATTN_VIEWS=1 SKEIN_GGML_NO_ATTN_GRAD_VIEWS=1), the same bits, within the reference's gradients
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Sum, Transpose};
mt_srand(11);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
// [D, causal, Hq, Hk, T]
foreach ([[64, true, 9, 3, 130], [64, false, 4, 2, 50], [128, true, 2, 1, 70]] as [$D, $causal, $Hq, $Hk, $T]) {
    $v = ['q' => $f([2, $T, $Hq, $D]), 'k' => $f([2, $T, $Hk, $D]), 'v' => $f([2, $T, $Hk, $D]), 'r' => $f([2, $T, $Hq, $D])];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $o = new Transpose(new Attention(new Transpose($i['q'], 1, 2), new Transpose($i['k'], 1, 2), new Transpose($i['v'], 1, 2), null, null, $causal), 1, 2);
    $g = new Graph(['y' => $o] + Skein\grad(new Sum(new Mul($o, $i['r'])), ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']]));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    $run = function (bool $copies) use ($g, $v, $host) {
        foreach (['SKEIN_GGML_NO_ATTN_VIEWS', 'SKEIN_GGML_NO_ATTN_GRAD_VIEWS'] as $e) putenv($copies ? "$e=1" : $e);
        $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
        $r = array_map($host, $p->compute($g, $v));
        return [$r, $p->stats($g)['plans'][0]['backend_info']['view_copies'] ?? -1];
    };
    [$got, $nodes] = $run(false);
    [$copied, $nodes_copied] = $run(true);
    $run(false);
    $bad = [];
    foreach ($want as $k => $w) {
        $sc = max(1e-30, max(array_map('abs', $w))); $dr = 0.0;
        foreach ($w as $e => $x) $dr = max($dr, abs($x - $got[$k][$e]));
        if (!($dr <= 5e-3 * $sc)) $bad[] = sprintf('result %s from the reference %.2g', $k, $dr / $sc);
    }
    if ($got !== $copied) $bad[] = 'not the bits of the copies\' run';
    if (!($nodes === 0 && $nodes < $nodes_copied)) $bad[] = "$nodes copies of views, with the copies $nodes_copied";   /* (compiler 4: the copies of views, not all nodes: the run with copies can have as many nodes) */
    echo "D=$D causal=" . (int)$causal . " Hq=$Hq Hk=$Hk T=$T: ", $bad ? implode(', ', $bad) : 'no copies, the same bits, within the reference', "\n";
}
?>
--EXPECT--
D=64 causal=1 Hq=9 Hk=3 T=130: no copies, the same bits, within the reference
D=64 causal=0 Hq=4 Hk=2 T=50: no copies, the same bits, within the reference
D=128 causal=1 Hq=2 Hk=1 T=70: no copies, the same bits, within the reference
