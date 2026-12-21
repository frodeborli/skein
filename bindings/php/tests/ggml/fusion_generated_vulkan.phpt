--TEST--
ggml-vulkan (generated kernels as SPIR-V, Slang): fusion into generated kernels (compiler round 2, SKEIN_FUSE=1): a sum of 10 values (a kernel of as many operands as GGML_MAX_SRC, one more than a ggml custom node takes: refused when claimed, its operations run); a Float16 and a BFloat16 result of one kernel (two ggml types of one size), positions plus one (integers stay ggml's); a residual add, an RMS norm, a softmax and the stream read again as one kernel, a clamped gated activation over rows a reshape joins (T * k) as another, their rows known only when it runs (1 and 5 tokens, one plan source each); an add whose operand turns out broadcast at run time (two symbolic dimensions, one of them 1) is refused by the kernel's size check and runs as its operations: all as the reference within Float32 rounding
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-vulkan')) $c = true; if (!$c) die('skip needs ggml-vulkan'); if (!getenv('SKEIN_PHPT_VULKAN_KERNELS')) die('skip the plugin has no generated kernels on ggml-vulkan'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_VULKAN_KERNELS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, RmsNorm, Tanh, Sigmoid, Clamp, Softmax, Reshape, Sum, Cast};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$H = 384; $K = 4;
$x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
$e = new Input('e', DType::Float32, [1, 'seqk', 1, $H]); $b = new Input('b', DType::Float32, [1, 'other', $H]);
$sum = new Add(new Tanh($x), $r);
$n = new RmsNorm($sum, $T32($F($H, 3.0), [$H]), 1e-6);
$g1 = new Clamp($e, null, 7.0);
$h = $g1 * new Sigmoid($g1 * 1.702) * ($e + 1.0);
$hs = new Sum(new Reshape($h, [1, -1, $K, $H]) * 0.5, 2);   // (the T * k rows joined back to T: a reduction over k)
$bc = new Tanh(new Add($x, $b) * 2.0);
$pos = new Input('pos', DType::Int32, [1, 'seq', 1]);
$pn = new Cast(new Tanh($x) * 3.0, DType::Float16);   // (a Float16 result and a BFloat16 one of one kernel: held as one ggml type, read as two)
$pf = new Cast(new Tanh($x) * new Cast(new Add($pos, 1), DType::Float32), DType::BFloat16);   // (the integer add: the backend's, not fused)
$many = []; for ($j = 0; $j < 10; $j++) $many[] = new Input("m$j", DType::Float32, [1, 'seq', $H]);
$wide = new Tanh(array_reduce(array_slice($many, 1), fn($a, $m) => $a + $m, $many[0]));   // (10 operands: more than a ggml custom node takes (n_args < GGML_MAX_SRC); runs as its operations)
$g = new Graph(['n' => $n, 'next' => new Add($sum, new Mul($n, 0.5)), 'h' => $h, 'hs' => $hs, 'sm' => new Softmax($sum, -1), 'bc' => $bc, 'pn' => $pn, 'pf' => $pf, 'wide' => $wide]);
$bad = []; $gen = [];
foreach ([[1, 1], [5, 5], [5, 1]] as [$T, $Tb]) {
    $in = ['x' => $T32($F($T * $H, 1.0), [1, $T, $H]), 'r' => $T32($F($T * $H, 2.0), [1, $T, $H]), 'e' => $T32($F($T * $K * $H, 4.0), [1, $T * $K, 1, $H]), 'b' => $T32($F($Tb * $H, 5.0), [1, $Tb, $H]), 'pos' => Buffer::fromString(pack('l*', ...range(3, 2 + $T)))->view(DType::Int32, [1, $T, 1])];
    for ($j = 0; $j < 10; $j++) $in["m$j"] = $T32($F($T * $H, 6.0 + $j), [1, $T, $H]);
    $ref = (new Project(backend: 'reference'))->compute($g, $in);
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-vulkan')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $d]);
        $out = $p->compute($g, $in);
        foreach ($p->stats($g)['plans'] as $pl) $gen["T=$T"] = max($gen["T=$T"] ?? 0, $pl['backend_info']['gen_kernels'] ?? 0);
        foreach ($ref as $k => $t) {
            $half = $t->dtype === DType::Float16 || $t->dtype === DType::BFloat16;
            $f32 = fn($v) => $half ? array_values((new Project(backend: 'reference'))->compute(new Graph(['v' => new Cast($v, DType::Float32)]), []))[0] : $v;
            $a = unpack('g*', $f32($out[$k]->to(CpuDevice::get()))->buffer->toString()); $q = unpack('g*', $f32($t)->buffer->toString()); $m = 0.0;
            if (count($a) !== count($q)) { $bad[] = "$d T=$T b=$Tb $k: " . count($a) . " values, not " . count($q); continue; }
            foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
            if ($m > ($half ? 1e-2 : 2e-5)) $bad[] = "$d T=$T b=$Tb $k: $m from the reference";
        }
    }
}
foreach ($gen as $k => $v) if ($v < 2) $bad[] = "$k: $v generated kernels ran";
echo $bad ? implode("\n", $bad) : 'as the reference; generated kernels ran', "\n";
?>
--EXPECT--
as the reference; generated kernels ran
