--TEST--
ggml-cuda (ternary round 2): a Q2_0 weight's product under numerics 'llama.cpp' of q2s_rows activation rows is the plugin's own (ternary.cu, int8 tensor cores). Its expression-level definition is the reference's product of the Q8_1-quantised activation and the dequantised weight (MatMul(Cast(Cast(x, q8_1), Float32), Cast(W, Float32))), and it is within 1e-5 of that for 1 to 32 rows. Its order is fixed: the host's evaluation of that order (each 64-block's two integer sums times the activation's scales, times the weight's scale, added in order within chunks of K, the chunks in order; Float32, round to nearest) gives the same bits, and a row's bits are the same for any number of rows (q2s_rows=1:32). Shapes with a partial 32-row group and with K in several chunks; the kernel is used (its bits are not ggml's MMVQ's, q2s_rows=none)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

function f32(float $v): float { return unpack('g', pack('g', $v))[1]; }
/* Float32 to Float16, round to nearest even (normal range: the values here) */
function to_half(float $v): float
{
    if ($v == 0.0) return 0.0;
    $sc = 2 ** (floor(log(abs($v), 2)) - 10);
    if (abs($v) / $sc >= 2048) $sc *= 2; elseif (abs($v) / $sc < 1024) $sc /= 2;   /* (log's rounding at a power of two) */
    $r = $v / $sc; $f = floor($r); $d = $r - $f;
    return ($d > 0.5 || ($d == 0.5 && fmod($f, 2) != 0) ? $f + 1 : $f) * $sc;
}
function half(int $h): float { $e = ($h >> 10) & 0x1f; $m = $h & 0x3ff; $v = $e ? (1 + $m / 1024) * 2 ** ($e - 15) : $m / 1024 * 2 ** -14; return $h & 0x8000 ? -$v : $v; }
/* the definition's order on the host (ternary.cu: q2s_split, k_quant, k_q2s, k_chunks) */
function q2s_host(string $bytes, array $x, int $T, int $K, int $N): array
{
    $nb = intdiv($K, 64); $groups = intdiv($N + 31, 32);
    $S = max(1, min($nb, intdiv(2048 + $groups - 1, $groups))); $chunk = min(32, intdiv($nb + $S - 1, $S)); $S = intdiv($nb + $chunk - 1, $chunk);
    $y = [];
    for ($t = 0; $t < $T; $t++) {
        $q = []; $d = []; $s = [];
        for ($j = 0; $j < $K / 32; $j++) {
            $amax = 0.0;
            for ($i = 0; $i < 32; $i++) $amax = max($amax, abs($x[$t * $K + $j * 32 + $i]));
            $dq = f32($amax / 127); $s[$j] = 0;
            for ($i = 0; $i < 32; $i++) { $v = $amax == 0.0 ? 0 : (int)round(f32($x[$t * $K + $j * 32 + $i] / $dq)); $q[$j * 32 + $i] = $v; $s[$j] += $v; }
            $d[$j] = to_half($dq);   // (Q8_1 keeps d as Float16)
        }
        for ($n = 0; $n < $N; $n++) {
            $tot = 0.0;
            for ($c = 0; $c < $S; $c++) {
                $a = 0.0;
                for ($k = $c * $chunk; $k < min($nb, ($c + 1) * $chunk); $k++) {
                    $o = ($n * $nb + $k) * 18;
                    $wd = f32(half(unpack('v', $bytes, $o)[1]));
                    $i2 = [0, 0];
                    for ($e = 0; $e < 64; $e++) $i2[$e >> 5] += ((ord($bytes[$o + 2 + ($e >> 2)]) >> (2 * ($e & 3))) & 3) * $q[$k * 64 + $e];
                    $p = f32($wd * f32(f32($d[2 * $k] * ($i2[0] - $s[2 * $k])) + f32($d[2 * $k + 1] * ($i2[1] - $s[2 * $k + 1]))));
                    $a = f32($a + $p);
                }
                $tot = $c === 0 ? $a : f32($tot + $a);
            }
            $y[$t * $N + $n] = $tot;
        }
    }
    return $y;
}

$out = [];
foreach ([[512, 48, 32], [4096, 100, 32], [2112, 66000, 0]] as [$K, $N, $H]) {   // (the last: 2063 row groups, one chunk of all 33 blocks by the pair count; at most 32 a chunk, which 32 rows' staging needs. $H: the rows checked on the host)
    mt_srand(11 + $K);
    $bytes = '';
    for ($b = 0; $b < $N * $K / 64; $b++) {
        $bytes .= pack('v', 0x2c00 + mt_rand(0, 0x3ff));
        if ($H === 0) { $bytes .= random_bytes(16); continue; }   // (codes 0..3: Q2_0's values -1..2; fast for the large shape)
        for ($i = 0; $i < 16; $i++) $bytes .= chr(mt_rand(0, 2) | mt_rand(0, 2) << 2 | mt_rand(0, 2) << 4 | mt_rand(0, 2) << 6);
    }
    $w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q2_0', [$N, $K]);
    $wt = new Permute(new Cast($w, DType::Float32), [1, 0]);
    $x = nop_rand([32, $K], 2);
    $xf = nop_flat($x);
    $run = function (int $T, string $rows, bool $ref = false) use ($wt, $xf, $K) {
        $in = new Input('x', DType::Float32, [$T, $K]);
        $g = new Graph(['y' => new MatMul(new Cast(new Cast($in, 'q8_1'), DType::Float32), $wt)]);
        $xs = Buffer::fromString(pack('g*', ...array_slice($xf, 0, $T * $K)))->view(DType::Float32, [$T, $K]);
        $p = $ref ? new Project(backend: 'reference') : new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'q2s_rows' => $rows], numerics: 'llama.cpp');
        return nop_flat($p->compute($g, ['x' => $xs])[0]);
    };
    $bad = [];
    $all = $run(32, '1:32');
    $host = $H ? q2s_host($bytes, $xf, $H, $K, $N) : [];
    if ($H && array_slice($all, 0, $H * $N) !== $host) { $n = 0; foreach ($all as $i => $v) if ($v !== $host[$i]) $n++; $bad[] = "$n values of the first $H rows are not the host's bits"; }
    foreach ($H ? [1, 2, 3, 5, 8, 9, 16, 17] : [1, 16] as $T) {
        $got = $run($T, '1:32');
        if ($got !== array_slice($all, 0, $T * $N)) $bad[] = "$T rows: not the bits of those rows in a product of 32";
    }
    foreach ($H ? [1, 3, 8, 16, 32] : [1] as $T) {
        $want = $run($T, '', true);
        $got = $run($T, '1:32');
        $m = max(array_map('abs', $want)); $d = 0;
        foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
        if ($d > 1e-5 * $m) $bad[] = "$T rows: $d from the reference (largest $m)";
    }
    if ($run(8, 'none') === $run(8, '1:32')) $bad[] = 'q2s_rows=none gives the same bits: the own kernel is not used';
    $out[] = "K=$K N=$N: " . ($bad ? implode('; ', $bad) : ($H ? "the host's bits, " : '') . "the same for any rows, within 1e-5 of the reference");
}
echo implode("\n", $out), "\n";
?>
--EXPECT--
K=512 N=48: the host's bits, the same for any rows, within 1e-5 of the reference
K=4096 N=100: the host's bits, the same for any rows, within 1e-5 of the reference
K=2112 N=66000: the same for any rows, within 1e-5 of the reference
