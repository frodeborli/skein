--TEST--
ggml: products of one activation with constant weights of one dtype are joined (round 83): x @ W1^T, x @ W2^T, x @ W3^T become one product of the weights joined once when the plan is made, each result a view of its rows; whatever the weights are called, for one row and several, Float16 weights widened and Float32 ones, at matmul precision 'high' and 'highest' (the joined product exact where the separate ones would be). Not a product of another activation, not one of another weight dtype, not a weight read elsewhere, not a GLU's gate and up of one row (ggml-cuda fuses those; at more rows they are joined, the GLU a generated kernel), and not on a device whose memory is the host's (ggml-cpu, Metal: the weights are read where they are, a joined one would be a copy). The plan holds no more than without the join; every result agrees with the reference backend. A joined weight of captured tensors as they are is read from them again after reside('drop'), keeping nothing in host memory (round 83: it was kept, as a weight made on the host)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Cast, MatMul, Permute, Silu};
$K = 256;
$f32 = fn(array $s, callable $f) => Buffer::fromString(pack('g*', ...array_map($f, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$one = fn($r) => is_array($r) ? reset($r) : $r;
$flat = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); $o = []; $j = $t->jsonSerialize(); array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$h = fn($t) => $one((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($t, DType::Float16)]), []));
$w = fn(int $n, int $seed) => $f32([$n, $K], fn($i) => sin($i * 0.37 + $seed) * 0.05);
/* a product as a model writes it: x @ W^T, a Float16 weight widened first */
$lin = fn($x, $wt) => new MatMul($x, new Permute($wt->dtype === DType::Float32 ? $wt : new Cast($wt, DType::Float32), [1, 0]));
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $unified = str_starts_with($dev, 'ggml-cpu') || str_starts_with($dev, 'ggml-metal');
    foreach ([1, 5] as $rows) {
        foreach ([false, true] as $half) {
            $W = array_map(fn($n, $k) => $half ? $h($w($n, $k)) : $w($n, $k), [96, 16, 16, 64, 64, 32, 48], range(1, 7));
            $other = $half ? $w(40, 8) : $h($w(40, 8));   /* (the other weight dtype) */
            $x = new Input('x', DType::Float32, [$rows, $K]);
            $y = new Input('y', DType::Float32, [$rows, $K]);
            $graphs = [   /* name => [graph, products joined] */
                'three of x' => [new Graph(['a' => $lin($x, $W[0]), 'b' => $lin($x, $W[1]), 'c' => $lin($x, $W[2])]), 3],
                'three of x, one of y, one of another dtype' => [new Graph(['a' => $lin($x, $W[0]), 'b' => $lin($x, $W[1]), 'c' => $lin($x, $W[2]), 'd' => $lin($y, $W[5]), 'e' => $lin($x, $other)]), 3],
                /* (compiler 4) ggml-cuda computes a GLU inside its products' kernel for one row only (ggml_cuda_should_fuse_mul_mat_vec_f(): dst->ne[1]
                 * == 1): there the gate and up stay apart. At more rows fusion takes silu and mul into a generated kernel and the products are
                 * joined, which is faster than apart with ggml's GLU (K 1024, N 3072, a run: 5 rows 65 against 72 us, 32 rows 93 against 106,
                 * 128 rows 103 against 114) */
                'a gate and up' => [new Graph(['h' => new Silu($lin($x, $W[3])) * $lin($x, $W[4])]), str_starts_with($dev, 'ggml-cuda') && $rows > 1 ? 2 : 0],
                'a weight read twice' => [new Graph(['a' => $lin($x, $W[5]), 'b' => $lin($x, $W[6]), 'c' => $lin($y, $W[5])]), 0],
                'a weight also added' => [new Graph(['a' => $lin($x, $W[1]), 'b' => $lin($x, $W[2]), 'c' => new Add($W[2], $W[1])]), 0],
            ];
            $xy = ['x' => $f32([$rows, $K], fn($i) => cos($i * 0.1)), 'y' => $f32([$rows, $K], fn($i) => sin($i * 0.2))];
            foreach ($graphs as $name => [$g, $joins]) foreach (['high', 'highest'] as $prec) {
                $in = array_intersect_key($xy, $g->inputs);
                $want = array_map($flat, (new Project(backend: 'reference'))->compute($g, $in));
                $run = function (bool $join) use ($g, $in, $dev, $flat, $prec, $unified, $name) {
                    putenv($join ? 'SKEIN_GGML_NO_JOIN' : 'SKEIN_GGML_NO_JOIN=1');
                    $gp = new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: $prec);
                    $got = array_map($flat, $gp->compute($g, $in));
                    putenv('SKEIN_GGML_NO_JOIN');
                    $info = $gp->stats($g)['plans'][0]['backend_info'];
                    if ($join && !$unified && $name === 'three of x') {   /* (the others' weights of another dtype may be made on the host) */
                        $gp->reside($g, 'drop');
                        $m = array_values($gp->memory($g))[0];
                        $info['kept_after_drop'] = $m['kept_in_host'];
                        $info['same_after_drop'] = array_map($flat, $gp->compute($g, $in)) === $got;
                    }
                    return [$got, $info];
                };
                [$got, $info] = $run(true);
                [, $plain] = $run(false);
                $d = 0;
                foreach ($want as $k => $vals) foreach ($vals as $j => $v) $d = max($d, abs($v - $got[$k][$j]));
                $label = "$dev, $rows rows, " . ($half ? 'f16' : 'f32') . ", $prec, $name";
                if ($unified) $joins = 0;
                if ($info['joined_products'] !== $joins) echo "$label: {$info['joined_products']} products joined, want $joins\n";
                if ($d > 2e-3 * 0.05 * $K) echo "$label: differs by $d\n";
                if (isset($info['kept_after_drop']) && (!$info['same_after_drop'] || ($info['kept_after_drop'] > 0 && (!$half || $prec === 'high'))))
                    echo "$label: after reside('drop'): {$info['kept_after_drop']} bytes kept in host memory, ", $info['same_after_drop'] ? 'the same' : 'other', " results\n";
                if ($info['held_bytes'] > $plain['held_bytes']) echo "$label: holds {$info['held_bytes']} bytes, {$plain['held_bytes']} without the join\n";
            }
        }
    }
}
echo "done\n";
?>
--EXPECT--
done
