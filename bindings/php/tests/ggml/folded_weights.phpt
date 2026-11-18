--TEST--
ggml: a product's weight made of captured tensors only (an FP8 weight times its per-channel or block scales, as load() reads FP8 checkpoints) is made once when the plan is made, not at every run (one node a run), and an NVFP4 weight divided by its global scale stays NVFP4 (the product, then the division: two nodes); both equal the reference backend on every ggml device
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized, Take};

$K = 256; $N = 64;
$f32 = fn(array $s, callable $f) => Buffer::fromString(pack('g*', ...array_map($f, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$i64 = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$one = fn($r) => is_array($r) ? reset($r) : $r;
$flat = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); $o = []; $j = $t->jsonSerialize(); array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$w8 = $one((new Project(backend: 'reference'))->compute((new Graph(['w' => new Cast($f32([$N, $K], fn($i) => sin($i * 0.37) * 3), DType::Float8E4M3FN)])), []));
$perChannel = new Cast($w8, DType::Float32) * $f32([$N, 1], fn($i) => 0.01 + $i * 1e-4);
$blocks = $f32([$N / 32, $K / 128], fn($i) => 0.02 + $i * 3e-3);   // 32 x 128 blocks, taken per row and per column
$blockScaled = new Cast($w8, DType::Float32) * new Take(new Take($blocks, $i64(array_map(fn($r) => intdiv($r, 32), range(0, $N - 1))), 0), $i64(array_map(fn($c) => intdiv($c, 128), range(0, $K - 1))), 1);
mt_srand(9);
$bytes = '';
for ($b = 0; $b < $N * $K / 64; $b++) { $blk = ''; for ($i = 0; $i < 36; $i++) $blk .= chr(mt_rand(0, 255)); for ($s = 0; $s < 4; $s++) $blk[$s] = chr(mt_rand(0x20, 0x40)); $bytes .= $blk; }
$nv = new Cast(new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'nvfp4', [$N, $K]), DType::Float32) / Buffer::fromString(pack('g', 448.0 * 6))->view(DType::Float32, []);   // (a 0-d captured scale)
$x = new Input('x', DType::Float32, [3, $K]);
$xs = ['x' => $f32([3, $K], fn($i) => cos($i * 0.1))];
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $cpu = str_contains($dev, 'cpu');
    foreach (['fp8 per channel' => $perChannel, 'fp8 blocks' => $blockScaled, 'nvfp4 / global' => $nv] as $name => $w) {
        $g = new Graph(['y' => new MatMul($x, new Permute($w, [1, 0]))]);
        $want = $flat($one((new Project(backend: 'reference'))->compute($g, $xs)));
        $gp = new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: $cpu ? null : 'high');
        $got = $flat($one($gp->compute($g, $xs)));
        $m = max(array_map('abs', $want)); $d = 0;
        foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
        $info = $gp->stats($g)['plans'][0]['backend_info'];
        $ok = $d <= ($cpu ? 1e-5 : 2e-3) * $m;
        if ($cpu || !$ok) echo "$name: ", $ok ? 'agrees' : "differs by $d of $m on $dev", ", nodes {$info['nodes']}\n";
        elseif ($info['nodes'] !== ($name === 'nvfp4 / global' ? 2 : 1)) echo "$name on $dev: {$info['nodes']} nodes\n";
    }
}
?>
--EXPECT--
fp8 per channel: agrees, nodes 1
fp8 blocks: agrees, nodes 1
nvfp4 / global: agrees, nodes 2
