--TEST--
matmul_nbits with blocks of 128 (issue #12: compressed-tensors pack-quantized, symmetric, group 128, no zero points; before, the ggml plugin took only blocks of 32 and the product was a dense Float32 weight the placement counted whole: "no memory for the weights (the program needs 94.78 GB)" for a 27B): the same results as the reference backend, with and without zero points, on every ggml device, and the weights stay 4-bit
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) echo 'skip no ggml plugin'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMulNbits, Project};

$N = 256; $K = 1024; $blk = 128; $nb = $K / $blk;
mt_srand(12);
$mk = function (bool $zeros) use ($N, $K, $blk, $nb) {
    $qb = ''; for ($i = 0; $i < $N * $K / 2; $i++) $qb .= chr(mt_rand(0, 255));
    $zb = ''; for ($i = 0; $i < $N * $nb / 2; $i++) $zb .= chr(mt_rand(0, 255));
    $sv = []; for ($i = 0; $i < $N * $nb; $i++) $sv[] = mt_rand(100, 999) / 99991.0;
    return [Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]),
        Buffer::fromString(pack('g*', ...$sv))->view(DType::Float32, [$N, $nb])->convert(DType::Float16),
        $zeros ? Buffer::fromString($zb)->view(DType::UInt4, [$N, $nb]) : null];
};
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->convert(DType::Float32)->toArray();
$devs = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc')));
foreach ([true, false] as $zeros) {
    [$q, $s, $z] = $mk($zeros);
    foreach ([1, 5] as $rows) {
        $x = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37) / 2, range(0, $rows * $K - 1))))->view(DType::Float32, [$rows, $K])->convert(DType::Float16);
        $g = new Graph(['y' => new MatMulNbits(new Input('x', DType::Float16, [$rows, $K]), $q, $s, $z, $N, $K, $blk)]);
        $want = $host((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
        $bad = [];
        foreach ($devs as $d) {
            $p = new Project(backend: 'ggml', options: ['device' => $d]);
            $got = $host($p->compute($g, ['x' => $x])[0]);
            $worst = 0.0;
            foreach ($want as $r => $row) foreach ($row as $c => $v) $worst = max($worst, abs($got[$r][$c] - $v) / (abs($v) + 0.05));
            $t = $p->placement($g)['stages'][0]['temporary_guess'];   // (before, on a GPU: the product decomposed into a dense Float32 weight, N K 4 bytes, counted as temporary memory; the CPU's exact products are dense by design)
            if ($worst >= 0.01) $bad[] = "$d: results differ by $worst";
            if (!str_starts_with($d, 'ggml-cpu') && $t >= $N * $K * 4 / 2) $bad[] = "$d: dense weight ($t bytes of temporary memory)";
        }
        printf("%s, %d rows: %s\n", $zeros ? 'zero points' : 'symmetric', $rows, $bad ? implode('; ', $bad) : 'as the reference on ' . (in_array('ggml-cpu:0', $devs) ? 'the CPU' : 'NO CPU') . ' and every ggml device, 4-bit weights kept');
    }
}
?>
--EXPECT--
zero points, 1 rows: as the reference on the CPU and every ggml device, 4-bit weights kept
zero points, 5 rows: as the reference on the CPU and every ggml device, 4-bit weights kept
symmetric, 1 rows: as the reference on the CPU and every ggml device, 4-bit weights kept
symmetric, 5 rows: as the reference on the CPU and every ggml device, 4-bit weights kept
