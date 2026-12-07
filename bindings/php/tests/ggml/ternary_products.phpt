--TEST--
ggml: Q2_0, Q1_0 and IQ4_NL weights (GGUF types 42, 41, 20: the ternary bonsai-2 files are Q2_0) on every ggml device: a product with the dequantised weight at matmul precision 'highest' equals the reference backend's within 1e-6 (one, five and forty rows; at the default precision a device may round the activation to TF32, ternary round 4); with llama.cpp's Q8_1 activation (numerics 'llama.cpp': ggml's integer products) within 1e-5 of the reference's product of the same quantised activation (forty rows: 1e-3, ggml-cuda's MMQ quantising a Q2_0 product's activation itself, its d in Float32, as llama.cpp; it was held as Q8_0 and dequantised first, ternary round 2); a lookup of rows in a Q2_0 table is the reference's dequantisation bit for bit
--SKIPIF--
<?php if (!extension_loaded('skein') || !(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized, Take};

$K = 512; $N = 48;
$devs = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cpu') || str_starts_with($d, 'ggml-cuda')));
foreach (['q2_0' => [64, 18], 'q1_0' => [128, 18], 'iq4_nl' => [32, 18]] as $f => [$bs, $bb]) {
    mt_srand(5);
    $bytes = '';
    for ($b = 0; $b < $N * $K / $bs; $b++) {
        $blk = pack('v', 0x2c00 + mt_rand(0, 0x3ff));   // a Float16 scale in [1/16, 1/8)
        for ($i = 2; $i < $bb; $i++) $blk .= chr($f === 'q2_0' ? (mt_rand(0, 2) | mt_rand(0, 2) << 2 | mt_rand(0, 2) << 4 | mt_rand(0, 2) << 6) : mt_rand(0, 255));   // (Q2_0: ternary, q 0..2)
        $bytes .= $blk;
    }
    $w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $f, [$N, $K]);
    $wt = new Permute(new Cast($w, DType::Float32), [1, 0]);
    foreach ([1, 5, 40] as $T) {   // (40: ggml-cuda's MMQ; a Q2_0 product there takes the activation's source, ternary round 2)
        $x = nop_rand([$T, $K], 2);
        $in = new Input('x', DType::Float32, [$T, $K]);
        /* ('exact': at matmul precision 'highest', Float32's product of the dequantised weight, which the 1e-6 bound is; at the default ('medium')
         * a device's batched products may round the activation to TF32's 11 bits: the RTX PRO 6000's did, 1.5e-4, within that precision's contract.
         * ternary round 4) */
        $g = new Graph(['y' => new MatMul($in, $wt, Skein\Precision::Highest)]);
        $q = new Graph(['y' => new MatMul(new Cast(new Cast($in, 'q8_1'), DType::Float32), $wt)]);
        $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
        $wantq = nop_flat((new Project(backend: 'reference'))->compute($q, ['x' => $x])[0]);
        $m = max(array_map('abs', $want));
        $bad = [];
        foreach ($devs as $dev) {
            /* (40 rows, ggml-cuda: MMQ quantises the Q2_0 product's activation itself, as llama.cpp, and keeps d in Float32 where the Q8_1 cast
             * of the reference holds it as Float16: 2^-11 of d, within Q8_1's contract) */
            foreach (['exact' => [$g, $want, 1e-6], 'llama.cpp' => [$q, $wantq, $T > 8 ? 1e-3 : 1e-5]] as $num => [$gr, $ref, $tol]) {
                $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev], numerics: $num))->compute($gr, ['x' => $x])[0]);
                $d = 0; foreach ($ref as $i => $v) $d = max($d, abs($v - $got[$i]));
                if ($d > $tol * $m) $bad[] = "$dev $num differs by $d of $m";
            }
        }
        echo "$f T=$T: ", $bad ? implode('; ', $bad) : 'exact within 1e-6, llama.cpp within ' . ($T > 8 ? '1e-3' : '1e-5') . ' on every device', "\n";
    }
    if ($f === 'q2_0') {   // the embedding of a ternary model: rows of the table
        $ids = Tensor::fromArray([3, 0, 47, 3], DType::Int64);
        $tg = new Graph(['r' => new Take(new Cast($w, DType::Float32), new Input('i', DType::Int64, [4]), 0)]);
        $want = (new Project(backend: 'reference'))->compute($tg, ['i' => $ids])[0];
        $bad = [];
        foreach ($devs as $dev) if (nop_flat((new Project(backend: 'ggml', options: ['device' => $dev]))->compute($tg, ['i' => $ids])[0]) !== nop_flat($want)) $bad[] = $dev;
        echo "q2_0 rows: ", $bad ? 'differ on ' . implode(', ', $bad) : 'bit for bit on every device', "\n";
    }
}
?>
--EXPECT--
q2_0 T=1: exact within 1e-6, llama.cpp within 1e-5 on every device
q2_0 T=5: exact within 1e-6, llama.cpp within 1e-5 on every device
q2_0 T=40: exact within 1e-6, llama.cpp within 1e-3 on every device
q2_0 rows: bit for bit on every device
q1_0 T=1: exact within 1e-6, llama.cpp within 1e-5 on every device
q1_0 T=5: exact within 1e-6, llama.cpp within 1e-5 on every device
q1_0 T=40: exact within 1e-6, llama.cpp within 1e-3 on every device
iq4_nl T=1: exact within 1e-6, llama.cpp within 1e-5 on every device
iq4_nl T=5: exact within 1e-6, llama.cpp within 1e-5 on every device
iq4_nl T=40: exact within 1e-6, llama.cpp within 1e-3 on every device
