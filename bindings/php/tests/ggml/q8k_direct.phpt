--TEST--
ggml-cuda (ternary round 3): a Q4_K or Q5_K product of a Q8_1 activation (numerics 'llama.cpp') of more than 8 rows hands ggml's MMQ the activation's source, which it quantises itself as llama.cpp does (d from the block's largest value in Float32, the sum of the quantised values times d): no own node (q8_round: one with the option q8k_direct=off, the dequantised values as before). Not the same bits as the cast's dequantised values (a q at a rounding edge, d and d * sum in Float16 apart; measured 1.4e-5 to 4.0e-5 of the largest value) but as near the reference backend's product of the cast as they are (both about 2e-4: MMQ's Float16 sums of the minimums' term), within 5e-4; 9, 64 and 512 rows
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 512; $N = 256;
foreach (['q4_k' => 144, 'q5_k' => 176] as $fmt => $bb) {
    mt_srand(11);
    $nb = $N * $K / 256;
    $bytes = '';
    for ($i = 0; $i < $nb * $bb; $i++) $bytes .= chr(mt_rand(0, 255));
    for ($b = 0; $b < $nb; $b++) foreach ([0, 2] as $o) $bytes[$b * $bb + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 d and dmin
    $w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $fmt, [$N, $K]);
    $wt = new Permute(new Cast($w, DType::Float32), [1, 0]);
    foreach ([9, 64, 512] as $T) {
        $in = new Input('x', DType::Float32, [$T, $K]);
        $x = nop_rand([$T, $K], 2);
        $g = new Graph(['y' => new MatMul(new Cast(new Cast($in, 'q8_1'), DType::Float32), $wt)]);
        $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
        $run = function (array $opt) use ($g, $x) {
            $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $opt, numerics: 'llama.cpp');
            return [nop_flat($p->compute($g, ['x' => $x])[0]), $p->stats($g)['plans'][0]['backend_info']['own_nodes']];
        };
        [$d, $dn] = $run([]);
        [$o, $on] = $run(['q8k_direct' => 'off']);
        $sc = max(array_map('abs', $want));
        $e = $eo = $er = 0.0;
        foreach ($want as $i => $v) { $e = max($e, abs($v - $d[$i]) / $sc); $eo = max($eo, abs($o[$i] - $d[$i]) / $sc); $er = max($er, abs($v - $o[$i]) / $sc); }
        printf("%s T=%d: own nodes %d (q8k_direct=off: %d), %s, %s\n", $fmt, $T, $dn, $on, $eo < 1e-4 ? 'within 1e-4 of the dequantised values\' result' : sprintf('%.2e from the dequantised values\' result', $eo),
            $e < 5e-4 && $e <= $er + 1e-5 ? 'as near the reference as they are' : sprintf('%.2e from the reference (the dequantised values: %.2e)', $e, $er));
    }
}
?>
--EXPECT--
q4_k T=9: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
q4_k T=64: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
q4_k T=512: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
q5_k T=9: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
q5_k T=64: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
q5_k T=512: own nodes 0 (q8k_direct=off: 1), within 1e-4 of the dequantised values' result, as near the reference as they are
