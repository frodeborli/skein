--TEST--
ggml-cuda: the runs of one loop over tiles with a shorter last tile are ONE generated kernel (compiler round 10, design step 5): the standard library's flashAttention and flashDecoding at lengths their tiles do not divide run one generated kernel where a kernel per run is two (SKEIN_KERNEL_NO_JOIN=1; fusion off, so the loops' kernels are the only ones), with the attention operation's values, Float32 and Float16; two tiled axes (tiles of four shapes) are one kernel; and a joined kernel the backend does not take (more operands than a node of ggml's has, the tables of positions left as operands: SKEIN_KERNEL_NO_TABLES=1) runs as the kernels per run it decomposes into, not as plain operations. Run under compute-sanitizer memcheck before a change to the joined kernels is marked ready
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda');
if (!function_exists('Skein\lang\build')) die('skip needs SkeinLang'); ?>
--ENV--
SKEIN_FUSE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention, Reshape, Cast};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString()));
// the program's values and the generated kernels its plan ran, under the given switches
$run = function (string $src, array $shapes, array $in, array $env) use ($cuda, $host) {
    foreach ($env as $e) putenv("$e=1");
    $ins = []; foreach ($shapes as $nm => $sh) $ins[$nm] = new Input($nm, DType::Float32, $sh);
    $b = Skein\lang\build(__DIR__ . '/partial_tiles_one_kernel.skein', $ins, $src, ['kernels' => true]);
    foreach ($env as $e) putenv($e);
    $g = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $got = $host($p->compute($g, $in)[0]);
    $n = 0; foreach ($p->stats($g)['plans'] as $pl) $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0);
    return [$got, $n];
};
$near = function (array $a, array $b, float $tol) { if (count($a) !== count($b)) return 'other sizes'; $m = 0.0; foreach ($a as $i => $x) $m = max($m, abs($x - $b[$i])); return $m <= $tol ? 'the same values' : "$m apart"; };
foreach ([
    'flashAttention, causal, 33 queries (8 x 4 + 1) over 47 keys (8 x 5 + 7)' => [6, 3, 33, 47, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)', true, 'f32'],
    'flashAttention, 31 queries (8 x 3 + 7) over 49 keys (8 x 6 + 1)' => [6, 3, 31, 49, 16, 'flashAttention(q, k, v, qtile: 8, ktile: 8)', false, 'f32'],
    'flashAttention, Float16 (the matrix units), causal, 33 over 47' => [6, 3, 33, 47, 16, 'f32(flashAttention(f16(q), f16(k), f16(v), causal: true, qtile: 8, ktile: 8))', true, 'f16'],
    'flashDecoding, one query over 97 keys in 4 parts (25, 25, 25, 22)' => [6, 2, 1, 97, 16, 'flashDecoding(q, k, v, chunks: 4, ktile: 8)', false, 'f32'],
    'flashDecoding, Float16, 95 keys in 4 parts (24, 24, 24, 23)' => [6, 2, 1, 95, 16, 'f32(flashDecoding(f16(q), f16(k), f16(v), chunks: 4, ktile: 8))', false, 'f16'],
] as $what => [$hq, $hk, $t, $s, $d, $call, $causal, $dt]) {
    $src = "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => $call\n";
    $shapes = ['q' => [$hq, $t, $d], 'k' => [$hk, $s, $d], 'v' => [$hk, $s, $d]];
    $in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [$hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [$hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [$hk, $s, $d])];
    [$one, $n1] = $run($src, $shapes, $in, []);
    [$each, $n2] = $run($src, $shapes, $in, ['SKEIN_KERNEL_NO_JOIN']);
    [$refused, $n3] = $run($src, $shapes, $in, ['SKEIN_KERNEL_NO_TABLES']);
    $i2 = []; foreach ($shapes as $nm => $sh) $i2[$nm] = new Input($nm, DType::Float32, $sh);
    $h = fn($x) => $dt === 'f16' ? new Cast(new Cast($x, DType::Float16), DType::Float32) : $x;
    $ga = new Graph(['o' => new Attention($h(new Reshape($i2['q'], [1, $hq, $t, $d])), $h(new Reshape($i2['k'], [1, $hk, $s, $d])), $h(new Reshape($i2['v'], [1, $hk, $s, $d])), causal: $causal)]);
    $ref = $host((new Project(backend: 'reference'))->compute($ga, $in)[0]);
    $tol = $dt === 'f16' ? 2e-3 : 2e-5;
    echo "$what:\n  one kernel for the runs: ", "$n1 generated kernel against $n2 with a kernel per run, ", $near($one, $ref, $tol), " as the attention operation\n";
    echo "  a kernel per run: ", $near($each, $one, $tol), "\n";
    if (str_contains($what, 'causal')) echo "  the tables as operands (10 operands, more than the backend's node takes): ", "$n3 generated kernels, ", $near($refused, $one, $tol), "\n";
}
// two tiled axes, both ending short: 3 x 3 tiles of four shapes in two groups of tile rows
$src = "skein 1;\n(x: f32[a, b, d]) => foreach (x.tiles(3, 4) as i => t) concat {\n    let m = max(t, axis: 0);\n    yield sum(exp(t - m), axis: 0) * f32(1 + i);\n}\n";
$x = $rnd(7 * 10 * 5, 4.0);
$in = ['x' => $T32($x, [7, 10, 5])];
[$one, $n1] = $run($src, ['x' => [7, 10, 5]], $in, []);
[$each, $n2] = $run($src, ['x' => [7, 10, 5]], $in, ['SKEIN_KERNEL_NO_JOIN']);
$want = [];
for ($r = 0; $r < 7; $r += 3) for ($c = 0; $c < 10; $c += 4) for ($j = $c; $j < min($c + 4, 10); $j++) for ($e = 0; $e < 5; $e++) {
    $col = []; for ($i = $r; $i < min($r + 3, 7); $i++) $col[] = $x[($i * 10 + $j) * 5 + $e];
    $m = max($col); $sum = 0.0; foreach ($col as $v) $sum += exp($v - $m);
    $want[] = $sum * (1 + intdiv($r, 3) * 3 + intdiv($c, 4));
}
echo "two tiled axes (tiles of four shapes): $n1 generated kernel against $n2 with a kernel per run, ", $near($one, $want, 1e-4), " as computed here; a kernel per run: ", $near($each, $one, 1e-5), "\n";
?>
--EXPECT--
flashAttention, causal, 33 queries (8 x 4 + 1) over 47 keys (8 x 5 + 7):
  one kernel for the runs: 1 generated kernel against 2 with a kernel per run, the same values as the attention operation
  a kernel per run: the same values
  the tables as operands (10 operands, more than the backend's node takes): 2 generated kernels, the same values
flashAttention, 31 queries (8 x 3 + 7) over 49 keys (8 x 6 + 1):
  one kernel for the runs: 1 generated kernel against 2 with a kernel per run, the same values as the attention operation
  a kernel per run: the same values
flashAttention, Float16 (the matrix units), causal, 33 over 47:
  one kernel for the runs: 1 generated kernel against 2 with a kernel per run, the same values as the attention operation
  a kernel per run: the same values
  the tables as operands (10 operands, more than the backend's node takes): 2 generated kernels, the same values
flashDecoding, one query over 97 keys in 4 parts (25, 25, 25, 22):
  one kernel for the runs: 1 generated kernel against 2 with a kernel per run, the same values as the attention operation
  a kernel per run: the same values
flashDecoding, Float16, 95 keys in 4 parts (24, 24, 24, 23):
  one kernel for the runs: 1 generated kernel against 2 with a kernel per run, the same values as the attention operation
  a kernel per run: the same values
two tiled axes (tiles of four shapes): 1 generated kernel against 4 with a kernel per run, the same values as computed here; a kernel per run: the same values
