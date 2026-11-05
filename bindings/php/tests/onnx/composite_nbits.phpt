--TEST--
a named composite ("matmul_nbits", defined in PHP) runs as MatMulNBits on onnxruntime and through its decomposition on the reference backend, with the same result
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{composite, matmul, permute_dims, reshape, concat, bitwise_and, bitwise_right_shift, cast, slice};

$N = 8; $K = 64; $BS = 32; $nb = $K / $BS;
mt_srand(11);
$q = []; for ($r = 0; $r < $N; $r++) for ($c = 0; $c < $K; $c++) $q[$r][$c] = mt_rand(0, 15);
$bytes = ''; for ($r = 0; $r < $N; $r++) for ($c = 0; $c < $K; $c += 2) $bytes .= chr($q[$r][$c] | ($q[$r][$c + 1] << 4));
$B = Buffer::fromString($bytes, false)->view(DType::UInt4, [$N, $K]);
$sc = []; for ($i = 0; $i < $N * $nb; $i++) $sc[] = mt_rand(1, 50) / 100.0;
$S = Buffer::fromString(pack('g*', ...$sc), false)->view(DType::Float32, [$N, $nb]);
$Z = Buffer::fromString(implode('', array_map(fn() => chr(mt_rand(0, 255)), range(1, $N * ($nb / 2)))), false)->view(DType::UInt4, [$N, $nb]);

$decompose = function (array $ops, array $a) {
    [$x, $b, $s] = $ops;
    $z = $ops[3] ?? null;
    $n = $a['N']; $k = $a['K']; $bs = $a['block_size']; $nb = intdiv($k, $bs);
    $qv = reshape(cast($b, DType::Float32), [$n, $nb, $bs]);
    $zz = $z === null ? 8.0 : reshape(cast($z, DType::Float32), [$n, $nb, 1]);
    $w = reshape(($qv - $zz) * reshape($s, [$n, $nb, 1]), [$n, $k]);
    return [matmul($x, permute_dims($w, [1, 0]))];
};
$x = new Input('x', DType::Float32, [1, 1, $K]);
$xv = []; for ($i = 0; $i < $K; $i++) $xv[] = cos($i) + 0.25;
$xt = Buffer::fromString(pack('g*', ...$xv))->view(DType::Float32, [1, 1, $K]);
foreach ([false, true] as $withZeros) {
    $ops = $withZeros ? [$x, $B, $S, $Z] : [$x, $B, $S];
    [$y] = composite('matmul_nbits', $ops, ['N' => $N, 'K' => $K, 'bits' => 4, 'block_size' => $BS], [[DType::Float32, [1, 1, $N]]], $decompose, ['onnxruntime']);
    $g = new Graph(['y' => $y]);
    $ref = $g->withBackend('reference')->compute(['x' => $xt])[0]->jsonSerialize();
    $ort = $g->withBackend('onnxruntime')->compute(['x' => $xt])[0]->jsonSerialize();
    $d = 0.0;
    foreach ($ref[0][0] as $i => $v) $d = max($d, abs($v - $ort[0][0][$i]));
    echo $withZeros ? 'zero points' : 'default zero point', ': ', $d < 1e-4 ? 'same' : "DIFFERENT $d", "\n";
}
?>
--EXPECT--
default zero point: same
zero points: same
