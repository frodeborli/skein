--TEST--
ggml: a generated kernel reads an operand whose rows lie apart as it is (compiler round 5): the q and k of three products the plugin joins into one value, each a slice of its rows, normed per head by one kernel each; the operand's row stride is a parameter of the launch, so no copy is made before the kernel (SKEIN_KERNEL_NO_ROW_STRIDE=1: the copy, the same values)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE_MEMORY_RULE=0
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, RmsNorm, Reshape, Clamp, MatMul, Cast, Transpose};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$D = 256; $H = 4;
$x = new Input('x', DType::Float32, ['seq', $D]);
$W = fn(float $s) => new Cast(array_values((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($T32(array_map(fn($v) => $v * 0.05, $F($D * $D, $s)), [$D, $D]), DType::BFloat16)]), []))[0], DType::Float32);   // (BFloat16 weights, as a model's)
$part = fn(int $i) => new MatMul($x, new Transpose($W(10.0 + $i)));   // (three products of one value: the plugin joins them, each a slice of the joined result's rows)
$norm = fn($v, float $s) => new RmsNorm(new Reshape(new Clamp($v, -1.5, 1.5), [-1, $H, intdiv($D, $H)]), $T32($F(intdiv($D, $H), $s), [intdiv($D, $H)]), 1e-6);
$g = new Graph(['q' => $norm($part(0), 3.0), 'k' => $norm($part(1), 4.0), 'v' => $part(2)]);
$bad = []; $nodes = [];
foreach ([1, 5, 16] as $T) {
    $in = ['x' => $T32($F($T * $D, 1.0), [$T, $D])];
    $ref = (new Project(backend: 'reference'))->compute($g, $in);
    foreach (['', '1'] as $copy) {
        putenv('SKEIN_KERNEL_NO_ROW_STRIDE' . ($copy ? '=1' : ''));
        foreach (Skein\backends()['ggml'] as $d) {
            if (!str_starts_with($d, 'ggml-cuda')) continue;
            $p = new Project(backend: 'ggml', options: ['device' => $d]);
            $out = $p->compute($g, $in);
            $gen = 0;
            foreach ($p->stats($g)['plans'] as $pl) { $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0); $nodes[$T][$copy] = $pl['backend_info']['nodes'] ?? 0; }
            if (!$gen) $bad[] = "$d T=$T copy='$copy': no generated kernel ran";
            foreach ($ref as $k => $t) {
                $a = unpack('g*', $out[$k]->to(CpuDevice::get())->buffer->toString()); $q = unpack('g*', $t->buffer->toString()); $m = 0.0;
                if (count($a) !== count($q)) { $bad[] = "$d T=$T $k: " . count($a) . " values, not " . count($q); continue; }
                foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
                if (!($m <= 2e-4)) $bad[] = "$d T=$T copy='$copy' $k: $m from the reference";
            }
        }
    }
    if ($T > 1 && !($nodes[$T][''] < $nodes[$T]['1'])) $bad[] = "T=$T: {$nodes[$T]['']} nodes with the row stride, {$nodes[$T]['1']} with the copies: no copy was saved";
}
echo $bad ? implode("\n", $bad) : 'as the reference; the slices are read as they are', "\n";
?>
--EXPECT--
as the reference; the slices are read as they are
