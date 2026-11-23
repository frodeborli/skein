--TEST--
ggml-cuda, round 93: products of one activation by the plugin's own 4-bit AWQ kernel share its staging (the first stages it once and zeroes the outputs of the products after it, which skip the staging): three products of x (61, 200 and 33 outputs) and one of another activation between graphs of them, at every row count from 5 to 20 (the tensor cores, awq_mv_rows=0; above 16 rows no sharing), deterministic or not, give the reference backend's bits on exact inputs (integer activations, power-of-two scales), each product's as when it is alone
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
mt_srand(23);
$host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
$weight = function (int $N) use ($K, $nb) {
    $qb = ''; for ($i = 0; $i < intdiv($N * $K + 1, 2); $i++) $qb .= chr(mt_rand(0, 255));
    $zb = ''; for ($i = 0; $i < intdiv($N * $nb + 1, 2); $i++) $zb .= chr(mt_rand(0, 255));
    $v = []; for ($i = 0; $i < $N * $nb; $i++) $v[] = 2.0 ** -mt_rand(3, 6);
    return [Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]), Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$N, $nb])->convert(DType::Float16),
        Buffer::fromString($zb)->view(DType::UInt4, [$N, $nb]), $N];
};
$ws = [$weight(61), $weight(200), $weight(33)];
$wo = $weight(40);
$x = new Input('x', DType::Float16, ['t', $K]);
$x2 = new Input('x2', DType::Float16, ['t', $K]);
$mm = fn($in, $w) => new MatMulNbits($in, $w[0], $w[1], $w[2], $w[3], $K, 32);
$graphs = [
    'three of x' => new Graph(['a' => $mm($x, $ws[0]), 'b' => $mm($x, $ws[1]), 'c' => $mm($x, $ws[2])]),
    'two of x, one of x2 between' => new Graph(['a' => $mm($x, $ws[0]), 'o' => $mm($x2, $wo), 'b' => $mm($x, $ws[1])]),
];
$ref = new Project(backend: 'reference');
$bad = []; $n = 0;
foreach ([false, true] as $det) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_mv_rows' => '0'], numerics: 'exact', deterministic: $det);
    foreach (range(5, 20) as $T) {
        $in = [];
        foreach (['x', 'x2'] as $name) { $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = mt_rand(-3, 3); $in[$name] = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16); }
        foreach ($graphs as $gn => $g) {
            $args = $gn === 'three of x' ? ['x' => $in['x']] : $in;
            $want = $ref->compute($g, $args);
            $got = $p->compute($g, $args);
            foreach ($want as $i => $w) { $n++; if ($host($got[$i])->buffer->toString() !== $host($w)->buffer->toString()) $bad[] = "$gn, T=$T" . ($det ? ', deterministic' : '') . ": output $i other bits"; }
        }
    }
}
echo $bad ? implode("\n", array_slice($bad, 0, 10)) . "\n" : "$n products: the reference's bits\n";
?>
--EXPECT--
192 products: the reference's bits
