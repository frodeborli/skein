--TEST--
matmul_nbits (a named operation) runs as MatMulNBits on onnxruntime (it claims it: require_kernels passes) and as its decomposition on the reference backend, both equal to the product with the dequantised weight written here in primitives
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{matmul_nbits, matmul, permute_dims, reshape, concat, bitwise_and, bitwise_right_shift, cast, slice};

$N = 8; $K = 64; $BS = 32; $nb = $K / $BS;
mt_srand(11);
$q = []; for ($r = 0; $r < $N; $r++) for ($c = 0; $c < $K; $c++) $q[$r][$c] = mt_rand(0, 15);
$bytes = ''; for ($r = 0; $r < $N; $r++) for ($c = 0; $c < $K; $c += 2) $bytes .= chr($q[$r][$c] | ($q[$r][$c + 1] << 4));
$B = Buffer::fromString($bytes, false)->view(DType::UInt4, [$N, $K]);
$sc = []; for ($i = 0; $i < $N * $nb; $i++) $sc[] = mt_rand(1, 50) / 100.0;
$S = Buffer::fromString(pack('g*', ...$sc), false)->view(DType::Float32, [$N, $nb]);
$Z = Buffer::fromString(implode('', array_map(fn() => chr(mt_rand(0, 255)), range(1, $N * ($nb / 2)))), false)->view(DType::UInt4, [$N, $nb]);

$dense = function (array $ops, array $a) {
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
    $y = matmul_nbits($x, $B, $S, $withZeros ? $Z : null, $N, $K, $BS);
    $g = new Graph(['y' => $y]);
    $want = (new Graph(['y' => $dense($ops, ['N' => $N, 'K' => $K, 'block_size' => $BS])[0]]))->withBackend('reference')->compute(['x' => $xt])[0]->jsonSerialize();
    $ref = $g->withBackend('reference')->compute(['x' => $xt])[0]->jsonSerialize();
    $ort = $g->withBackend('onnxruntime', ['require_kernels' => true])->compute(['x' => $xt])[0]->jsonSerialize();
    $d = $e = 0.0;
    foreach ($want[0][0] as $i => $v) { $d = max($d, abs($v - $ort[0][0][$i])); $e = max($e, abs($v - $ref[0][0][$i])); }
    echo $withZeros ? 'zero points' : 'default zero point', ': ', $d < 1e-4 && $e < 1e-4 ? 'same' : "DIFFERENT $d $e", "\n";
}
?>
--EXPECT--
default zero point: same
zero points: same
