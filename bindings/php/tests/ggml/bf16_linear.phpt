--TEST--
ggml (round 101): a product of many rows with a BFloat16 weight takes a BFloat16 activation (Float32 sums, the tensor cores) at matmul precision 'medium', the default under prefer 'speed': within 'medium' of the reference on every device; ggml-cuda gave it to cuBLAS at Float32, which converted the whole weight to Float32 at every run (92% of a BF16 8B model's prefill); at 'highest' the product stays Float32
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute, Project};

$K = 512; $N = 384;
$w = (new Cast(nop_rand([$N, $K], 5), DType::BFloat16))->compute();
$wd = nop_flat((new Cast($w, DType::Float32))->compute());
$bad = [];
foreach ([32, 300] as $T) {   // (32: a batched decode step past the 16 rows of ggml's own kernels; 300: a prompt)
    $x = nop_rand([$T, $K], 6); $xv = nop_flat($x);
    $S = [];   // sum |w x| per output
    for ($t = 0; $t < $T; $t++) for ($n = 0; $n < $N; $n++) { $a = 0.0; for ($k = 0; $k < $K; $k++) $a += abs($wd[$n * $K + $k] * $xv[$t * $K + $k]); $S[] = $a; }
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$T, $K]), new Permute(new Cast(new Input('w', DType::BFloat16, [$N, $K]), DType::Float32), [1, 0]))]);   // (the weight an input, as a model's: a constant one is folded to Float32 when planned)
    $want = nop_flat((new Project(backend: 'reference', matmulPrecision: 'highest'))->compute($g, ['x' => $x, 'w' => $w])[0]);
    $err = function (array $got) use ($want, $S) { $e = 0.0; foreach ($want as $i => $v) $e = max($e, abs($got[$i] - $v) / max($S[$i], 1e-30)); return $e; };
    foreach (Skein\backends()['ggml'] as $dev) {
        $pm = new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: 'medium');
        $med = nop_flat($pm->compute($g, ['x' => $x, 'w' => $w])[0]);
        $hi = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: 'highest'))->compute($g, ['x' => $x, 'w' => $w])[0]);
        $line = "$T rows, $dev: medium " . ($err($med) <= matmul_bound('medium', $K) ? 'within its bound' : 'off by ' . $err($med)) . ', highest ' . ($err($hi) <= 2 ** -20 ? 'within 2^-20 S' : 'off by ' . $err($hi));
        if (str_starts_with($dev, 'ggml-cuda')) {
            $f32 = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev, 'linear_kernel' => 'off'], matmulPrecision: 'medium'))->compute($g, ['x' => $x, 'w' => $w])[0]);
            $line .= $med !== $f32 ? ', the staged BFloat16 product (not the one of linear_kernel=off)' : ', NOT the staged product';
        }
        if (!str_contains($line, 'medium within') || !str_contains($line, 'highest within') || str_contains($line, 'NOT')) $bad[] = $line;
    }
}
echo empty($bad) ? "every device within its precision; ggml-cuda: the staged BFloat16 product\n" : implode("\n", $bad) . "\n";
?>
--EXPECT--
every device within its precision; ggml-cuda: the staged BFloat16 product
