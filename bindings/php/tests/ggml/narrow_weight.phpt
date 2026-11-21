--TEST--
ggml: a Float32 product with a Float16 or BFloat16 weight widened to Float32 (a model holding its weights narrow and computing in Float32, round 83) reads the narrow weight as it is on GPU devices where the precision allows the activation rounded to the weight's dtype (Float16: high, BFloat16: medium); under a higher precision, and on ggml-cpu, the plan holds the Float32 weight only (one copy, for one row and several). Every case equals the reference backend within its precision (one row exactly)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute};

$K = 1024; $N = 512;
$f32 = fn(array $s, callable $f) => Buffer::fromString(pack('g*', ...array_map($f, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$one = fn($r) => is_array($r) ? reset($r) : $r;
$flat = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); $o = []; $j = $t->jsonSerialize(); array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$w = $f32([$N, $K], fn($i) => sin($i * 0.37) * 0.05);
$narrow = ['f16' => $one((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($w, DType::Float16)]), [])),
    'bf16' => $one((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($w, DType::BFloat16)]), []))];
$cases = [['f16', 1, 'high', 'narrow'], ['f16', 1, 'highest', 'f32'], ['f16', 32, 'high', 'narrow'], ['f16', 32, 'highest', 'f32'], ['bf16', 1, 'medium', 'narrow'], ['bf16', 1, 'high', 'f32'],
    ['bf16', 32, 'medium', 'narrow'], ['bf16', 32, 'high', 'f32']];
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $cpu = str_contains($dev, 'cpu');
    foreach ($cases as [$dt, $rows, $prec, $held]) {
        $x = new Input('x', DType::Float32, [$rows, $K]);
        $xs = ['x' => $f32([$rows, $K], fn($i) => cos($i * 0.1))];
        $g = new Graph(['y' => new MatMul($x, new Permute(new Cast($narrow[$dt], DType::Float32), [1, 0]))]);
        $want = $flat($one((new Project(backend: 'reference'))->compute($g, $xs)));
        $gp = new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: $prec);
        $got = $flat($one($gp->compute($g, $xs)));
        $s = 0; $d = 0;
        foreach ($want as $i => $v) { $d = max($d, abs($v - $got[$i])); }
        for ($i = 0; $i < $K; $i++) $s += 0.05;   // (a bound of sum |w x| per output)
        $tol = $held === 'narrow' && $rows > 1 ? ($dt === 'f16' ? 2e-3 : 1e-2) * $s : 1e-5 * $s;
        $bytes = $gp->stats($g)['plans'][0]['backend_info']['held_bytes'];
        $is = $bytes >= $N * $K * 4 ? 'f32' : ($bytes < $N * $K * 3 ? 'narrow' : "? ($bytes bytes)");
        $expect = $cpu ? 'f32' : $held;
        if ($d > $tol || $is !== $expect) echo "$dev $dt $rows rows at $prec: holds $is (expected $expect), differs by $d (tolerance $tol)\n";
    }
}
echo "done\n";
?>
--EXPECT--
done
