--TEST--
ggml-cuda, ternary round 8: the plugin's own 4-bit AWQ products of one activation are joined (a model's gate and up, its q, k and v): one product of the weights' rows one after another, repacked once, each result a view of its rows. Of one activation, K and zero points or none, weights read by nothing else; not at matmul precision 'highest'. Every result gives the reference backend's bits (exact inputs) at 1 to 20 rows, deterministic or not, the mat-vec and the tensor cores; the plan holds no more than without the join (SKEIN_GGML_NO_JOIN)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMulNbits};

$K = 448; $nb = $K / 32;
mt_srand(29);
$host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
$weight = function (int $N, bool $zeros = true) use ($K, $nb) {
    $qb = ''; for ($i = 0; $i < intdiv($N * $K + 1, 2); $i++) $qb .= chr(mt_rand(0, 255));
    $zb = ''; for ($i = 0; $i < intdiv($N * $nb + 1, 2); $i++) $zb .= chr(mt_rand(0, 255));
    $v = []; for ($i = 0; $i < $N * $nb; $i++) $v[] = 2.0 ** -mt_rand(3, 6);
    return [Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]), Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$N, $nb])->convert(DType::Float16),
        $zeros ? Buffer::fromString($zb)->view(DType::UInt4, [$N, $nb]) : null, $N];
};
$ws = [$weight(61), $weight(200), $weight(33)];
$nz = $weight(40, false); $shared = $weight(24); $wo = $weight(16);
$x = new Input('x', DType::Float16, ['t', $K]);
$x2 = new Input('x2', DType::Float16, ['t', $K]);
$mm = fn($in, $w) => new MatMulNbits($in, $w[0], $w[1], $w[2], $w[3], $K, 32);
/* three of x joined; one of x without zero points, one of x2, and a weight read by products of x and x2: not */
$g = new Graph(['a' => $mm($x, $ws[0]), 'b' => $mm($x, $ws[1]), 'n' => $mm($x, $nz), 'o' => $mm($x2, $wo), 'c' => $mm($x, $ws[2]),
    's1' => $mm($x, $shared), 's2' => $mm($x2, $shared)]);
$ref = new Project(backend: 'reference');
$bad = []; $n = 0;
$run = function (array $opt, bool $det, string $prec, array $args, bool $join) use ($g) {
    putenv($join ? 'SKEIN_GGML_NO_JOIN' : 'SKEIN_GGML_NO_JOIN=1');
    /* (an option of the default value: another plan than the joined one's, which the same options would reuse) */
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $opt + ($join ? [] : ['awq_mmq_from' => '128']), numerics: 'exact', deterministic: $det, matmulPrecision: $prec);
    $r = $p->compute($g, $args);
    putenv('SKEIN_GGML_NO_JOIN');
    return [$r, $p->stats($g)['plans'][0]['backend_info']];
};
foreach ([[], ['awq_mv_rows' => '0']] as $opt) foreach ([false, true] as $det) foreach ([1, 2, 5, 8, 16, 20] as $T) {
    $in = [];
    foreach (['x', 'x2'] as $name) { $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = mt_rand(-3, 3); $in[$name] = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16); }
    $want = $ref->compute($g, $in);
    $label = json_encode($opt) . ", T=$T" . ($det ? ', deterministic' : '');
    [$got, $info] = $run($opt, $det, 'high', $in, true);
    [, $plain] = $run($opt, $det, 'high', $in, false);
    if ($info['joined_products'] !== 3) $bad[] = "$label: {$info['joined_products']} products joined, want 3";
    if ($plain['joined_products'] !== 0) $bad[] = "$label: {$plain['joined_products']} products joined without the join";
    if ($info['held_bytes'] > $plain['held_bytes']) $bad[] = "$label: holds {$info['held_bytes']} bytes, {$plain['held_bytes']} without the join";
    foreach ($want as $i => $w) { $n++; if ($host($got[$i])->buffer->toString() !== $host($w)->buffer->toString()) $bad[] = "$label: output $i other bits"; }
}
[, $info] = $run([], false, 'highest', $in, true);
if ($info['joined_products'] !== 0) $bad[] = "highest: {$info['joined_products']} products joined, want 0";
echo $bad ? implode("\n", array_slice($bad, 0, 10)) . "\n" : "$n products: the reference's bits\n";
?>
--EXPECT--
168 products: the reference's bits
