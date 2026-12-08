--TEST--
ggml-cuda, ternary round 7: a Float16, BFloat16 or Float32 weight of few rows times 2 to 16 activation rows is the plugin's own product (mv_f16.cuh: each product exact, Float32 sums), not ggml-cuda's tile kernel on fewer blocks than the device has SMs: within Float32 summation of the exact product (ggml's kernel rounds the activation to Float16, much farther off), more plugin nodes than with option mv16=off (ggml's); weight rows not a multiple of a block's (50); 1 row not this product; 17 rows of a Float16 weight go in parts of 16 rows (round 84), and the first part is (BFloat16 and Float32 weights of 17 rows: other paths)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute, Cast};

$K = 512;
mt_srand(5);
$ref = new Project(backend: 'reference');
$host = fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize();
$own = fn(Project $p, Graph $g) => array_sum(array_map(fn($pl) => $pl['backend_info']['own_nodes'] ?? 0, $p->stats($g)['plans']));
$on = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$off = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'mv16' => 'off']);
foreach ([[DType::Float16, 96], [DType::Float16, 50], [DType::BFloat16, 96], [DType::Float32, 96]] as [$dt, $N]) {
    $w = []; for ($i = 0; $i < $N * $K; $i++) $w[] = (mt_rand() / mt_getrandmax() - 0.5) / 8;
    $W = $ref->compute(new Graph(['w' => new Cast(new Input('w', DType::Float32, [$N, $K]), $dt)]), ['w' => Buffer::fromString(pack('g*', ...$w))->view(DType::Float32, [$N, $K])])[0];
    $wv = $ref->compute(new Graph(['w' => new Cast(new Input('w', $dt, [$N, $K]), DType::Float32)]), ['w' => $W])[0]->jsonSerialize();   // (the weight as stored)
    foreach ([1, 2, 3, 8, 16, 17] as $M) {
        $x = []; for ($i = 0; $i < $M * $K; $i++) $x[] = mt_rand() / mt_getrandmax() * 8 - 4;
        $xt = Buffer::fromString(pack('g*', ...$x))->view(DType::Float32, [$M, $K]);
        $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$M, $K]), new Permute($dt === DType::Float32 ? $W : new Cast($W, DType::Float32), [1, 0]))]);
        $err = function (array $y) use ($M, $N, $K, $x, $wv) {
            $e = 0.0;
            for ($r = 0; $r < $M; $r++) for ($n = 0; $n < $N; $n++) {
                $s = 0.0; $a = 0.0;
                for ($k = 0; $k < $K; $k++) { $p = $x[$r * $K + $k] * $wv[$n][$k]; $s += $p; $a += abs($p); }
                $e = max($e, abs($y[$r][$n] - $s) / $a);
            }
            return $e;
        };
        $eo = $err($host($on->compute($g, ['x' => $xt])[0]));
        $ef = $err($host($off->compute($g, ['x' => $xt])[0]));
        $no = $own($on, $g) - $own($off, $g);   // (the plugin's other nodes, as a BFloat16 product of 17 rows, are in both)
        printf("%s, %d weight rows, %d rows: %s%s\n", $dt->name, $N, $M, $no > 0 ? 'the plugin\'s product' : 'not the plugin\'s', $no > 0 ? ($eo < 1e-6 ? ', within Float32 sums' : ", off by $eo") : '');
        if ($no > 0 && $dt === DType::Float16 && $N === 96) {   // (ggml's tile kernel rounds the activation to Float16)
            if (!($ef > 10 * $eo)) echo "  ggml's kernel as near as the plugin's ($ef, $eo)\n";
        }
    }
}
?>
--EXPECT--
Float16, 96 weight rows, 1 rows: not the plugin's
Float16, 96 weight rows, 2 rows: the plugin's product, within Float32 sums
Float16, 96 weight rows, 3 rows: the plugin's product, within Float32 sums
Float16, 96 weight rows, 8 rows: the plugin's product, within Float32 sums
Float16, 96 weight rows, 16 rows: the plugin's product, within Float32 sums
Float16, 96 weight rows, 17 rows: the plugin's product, within Float32 sums
Float16, 50 weight rows, 1 rows: not the plugin's
Float16, 50 weight rows, 2 rows: the plugin's product, within Float32 sums
Float16, 50 weight rows, 3 rows: the plugin's product, within Float32 sums
Float16, 50 weight rows, 8 rows: the plugin's product, within Float32 sums
Float16, 50 weight rows, 16 rows: the plugin's product, within Float32 sums
Float16, 50 weight rows, 17 rows: the plugin's product, within Float32 sums
BFloat16, 96 weight rows, 1 rows: not the plugin's
BFloat16, 96 weight rows, 2 rows: the plugin's product, within Float32 sums
BFloat16, 96 weight rows, 3 rows: the plugin's product, within Float32 sums
BFloat16, 96 weight rows, 8 rows: the plugin's product, within Float32 sums
BFloat16, 96 weight rows, 16 rows: the plugin's product, within Float32 sums
BFloat16, 96 weight rows, 17 rows: not the plugin's
Float32, 96 weight rows, 1 rows: not the plugin's
Float32, 96 weight rows, 2 rows: the plugin's product, within Float32 sums
Float32, 96 weight rows, 3 rows: the plugin's product, within Float32 sums
Float32, 96 weight rows, 8 rows: the plugin's product, within Float32 sums
Float32, 96 weight rows, 16 rows: the plugin's product, within Float32 sums
Float32, 96 weight rows, 17 rows: not the plugin's
