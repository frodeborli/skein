<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\models\Quantized;
use Skein\safetensors\Weights;
use function Skein\safetensors\save;
use function Skein\cast;

/** a compressed-tensors pack-quantized layer of random 4-bit weights: [dense float matrix W[N][K], file path] */
function make_pack_quantized(string $dir, string $name, int $n, int $k, int $group, bool $zeroPoints, int $seed = 1): array
{
    mt_srand($seed);
    $nb = intdiv($k, $group);
    $q = []; $zp = []; $scale = [];
    for ($r = 0; $r < $n; $r++) {
        for ($b = 0; $b < $nb; $b++) {
            $scale[$r][$b] = (mt_rand(1, 100)) / 1000.0;
            $zp[$r][$b] = $zeroPoints ? mt_rand(0, 15) : 8;
        }
        for ($c = 0; $c < $k; $c++) { $q[$r][$c] = mt_rand(0, 15); }
    }
    $w = [];
    for ($r = 0; $r < $n; $r++) for ($c = 0; $c < $k; $c++) { $w[$r][$c] = ($q[$r][$c] - $zp[$r][intdiv($c, $group)]) * $scale[$r][intdiv($c, $group)]; }
    // pack: 8 consecutive features to an int32 (feature j in nibble j), zero points 8 rows to an int32
    $packed = [];
    for ($r = 0; $r < $n; $r++) for ($j = 0; $j < $k / 8; $j++) { $v = 0; for ($i = 0; $i < 8; $i++) { $v |= $q[$r][$j * 8 + $i] << (4 * $i); } $packed[] = $v > 0x7fffffff ? $v - 0x100000000 : $v; }
    $tensors = [
        "$name.weight_packed" => Buffer::fromString(pack('l*', ...$packed))->view(DType::Int32, [$n, intdiv($k, 8)]),
        "$name.weight_scale" => Buffer::fromString(pack('g*', ...array_merge(...$scale)))->view(DType::Float32, [$n, $nb]),
        "$name.weight_shape" => Buffer::fromString(pack('q*', $n, $k))->view(DType::Int64, [2]),
    ];
    if ($zeroPoints) {
        $z = [];
        for ($g = 0; $g < $n / 8; $g++) for ($b = 0; $b < $nb; $b++) { $v = 0; for ($i = 0; $i < 8; $i++) { $v |= $zp[$g * 8 + $i][$b] << (4 * $i); } $z[] = $v > 0x7fffffff ? $v - 0x100000000 : $v; }
        $tensors["$name.weight_zero_point"] = Buffer::fromString(pack('l*', ...$z))->view(DType::Int32, [intdiv($n, 8), $nb]);
    }
    save("$dir/w$seed.safetensors", $tensors);
    return [$w, "$dir/w$seed.safetensors"];
}

foreach ([['reference', null], ['onnxruntime', null]] as [$backend]) {
    t("quantized: compressed-tensors layer on the $backend backend (zero points, 4 blocks)", function () use ($backend) {
        if ($backend === 'onnxruntime' && !isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
        $dir = sys_get_temp_dir() . '/bq' . getmypid() . $backend; @mkdir($dir);
        foreach ([true, false] as $zp) {
            [$w, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, $zp, $zp ? 3 : 4);
            $weights = new Weights($path);
            $x = new Input('x', DType::Float32, [1, 1, 128]);
            $g = (new Graph(['y' => Quantized::linear($weights, 'layer.fc', $x, DType::Float32)]))->withBackend($backend);
            $xv = []; for ($i = 0; $i < 128; $i++) $xv[] = sin($i) + 0.5;
            $got = flat($g->compute(['x' => F($xv, [1, 1, 128])])[0]);
            $want = [];
            for ($r = 0; $r < 16; $r++) { $s = 0.0; for ($c = 0; $c < 128; $c++) $s += $w[$r][$c] * $xv[$c]; $want[] = $s; }
            close($got, $want, 1e-4, "zero points: " . json_encode($zp));
        }
        array_map('unlink', glob("$dir/*")); rmdir($dir);
    });
}

t('matmul_nbits_swiglu and matmul_nbits of one Float16 row on CUDA (the plugin\'s kernels: one launch for both, one for the two products of the same x) equal MatMulNBits bit for bit; the decomposition on the reference backend', function () {
    if (!isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
    $dir = sys_get_temp_dir() . '/bqs' . getmypid(); @mkdir($dir);
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $providers = [['cpu']];
    if (in_array('cuda:0', Skein\backends()['onnxruntime'], true)) $providers[] = ['cuda', 'cpu'];
    foreach ([[true, 128, 1024], [false, 32, 512], [true, 64, 1280]] as $ci => [$zp, $group, $k]) {
        [$wg, $pg] = make_pack_quantized($dir, 'mlp.gate_proj', 32, $k, $group, $zp, 21 + 10 * $ci);
        [$wu, $pu] = make_pack_quantized($dir, 'mlp.up_proj', 32, $k, $group, $zp, 22 + 10 * $ci);
        $G = new Weights($pg); $U = new Weights($pu);
        $og = Quantized::operands($G, 'mlp.gate_proj', DType::Float16); $ou = Quantized::operands($U, 'mlp.up_proj', DType::Float16);
        foreach ([[1, 1], [1, 3]] as [$b, $t]) {
            $x = new Input('x', DType::Float16, [$b, $t, $k]);
            $fused = Skein\matmul_nbits_swiglu($x, array_slice($og, 0, 3), array_slice($ou, 0, 3), 32, $k, $group);
            $plain = Skein\silu(Skein\matmul_nbits($x, ...array_slice($og, 0, 3), ...[32, $k, $group])) * Skein\matmul_nbits($x, ...array_slice($ou, 0, 3), ...[32, $k, $group]);
            $xv = []; for ($i = 0; $i < $b * $t * $k; $i++) $xv[] = sin($i * 0.37) * 0.8;
            $in = ['x' => cast(F($xv, [$b, $t, $k]), DType::Float16)->compute()];
            $want = flat(cast((new Graph(['y' => $plain]))->withBackend('reference')->compute($in)[0], DType::Float32));
            $ref = flat(cast((new Graph(['y' => $fused]))->withBackend('reference')->compute($in)[0], DType::Float32));
            close($ref, $want, 0.0, "reference zp=" . json_encode($zp) . " block $group T=$t");
            foreach ($providers as $p) {
                $a = flat(cast($host((new Graph(['y' => $fused]))->withBackend('onnxruntime', ['providers' => $p])->compute($in)[0]), DType::Float32));
                $u = flat(cast($host((new Graph(['y' => $plain]))->withBackend('onnxruntime', ['providers' => $p])->compute($in)[0]), DType::Float32));
                close($a, $u, 0.0, "{$p[0]} fused vs unfused zp=" . json_encode($zp) . " block $group T=$t");
                // and both equal ONNX Runtime's own MatMulNBits (the plugin's kernels off)
                $o = flat(cast($host((new Graph(['y' => $plain]))->withBackend('onnxruntime', ['providers' => $p, 'plugin_kernels' => false])->compute($in)[0]), DType::Float32));
                close($a, $o, 0.0, "{$p[0]} plugin kernels vs MatMulNBits zp=" . json_encode($zp) . " block $group T=$t");
                // MatMulNBits sums in Float16 per lane: an error relative to the largest output, not to each
                close($a, $want, 0.02 * max(array_map('abs', $want)), "{$p[0]} vs reference zp=" . json_encode($zp) . " block $group T=$t");
            }
        }
    }
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});

t('matmul_nbits of one Float16 row (UInt4 weights and zero points, block 32) on every iree target equals the reference: the decomposition multiplies and reduces so IREE fuses the dequantization into one dispatch; Vulkan cannot load i4, the plugin passes bytes and unpacks them', function () {
    if (!isset(Skein\backends()['iree'])) { echo "     (skipped: no iree backend)\n"; return; }
    $targets = ['iree-cpu' => []];
    foreach (Skein\iree\devices() as $d) if ($d['kind'] !== 'cpu' && !str_contains($d['label'], 'llvmpipe')) $targets[$d['name']] ??= ['target' => $d['name']];
    [$n, $k, $bs] = [64, 256, 32];
    $bytes = fn($c) => implode('', array_map(fn($i) => chr(($i * 37 + 11) % 256), range(1, $c)));
    $b = Buffer::fromString($bytes($n * $k / 2), false)->view(DType::UInt4, [$n, $k]);
    $z = Buffer::fromString($bytes($n * $k / $bs / 2), false)->view(DType::UInt4, [$n, $k / $bs]);
    $sc = cast(F(array_map(fn($i) => (($i * 13) % 100 + 1) / 5000, range(1, $n * $k / $bs)), [$n, $k / $bs]), DType::Float16)->compute();
    $x = new Input('x', DType::Float16, [1, 1, $k]);
    $g = new Graph(['y' => cast(Skein\matmul_nbits($x, $b, $sc, $z, $n, $k, $bs), DType::Float32)]);
    $in = ['x' => cast(F(array_map(fn($i) => sin($i) / 2, range(1, $k)), [1, 1, $k]), DType::Float16)->compute()];
    $want = flat($g->withBackend('reference')->compute($in)[0]);
    foreach ($targets as $name => $o) {
        $t = $g->withBackend('iree', $o)->compute($in)[0];
        close(flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), $want, 1e-3 * max(array_map('abs', $want)), $name);
    }
});
