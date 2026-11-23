<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\models\Quantized;
use Skein\safetensors\Weights;
use function Skein\safetensors\save;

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
    save($tensors, "$dir/w$seed.safetensors");
    return [$w, "$dir/w$seed.safetensors"];
}

foreach ([['reference', null], ['ggml', null]] as [$backend]) {
    t("quantized: compressed-tensors layer on the $backend backend (zero points, 4 blocks)", function () use ($backend) {
        if ($backend === 'ggml' && !isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
        $dir = sys_get_temp_dir() . '/bq' . getmypid() . $backend; @mkdir($dir);
        foreach ([true, false] as $zp) {
            [$w, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, $zp, $zp ? 3 : 4);
            $weights = new Weights($path);
            $x = new Input('x', DType::Float32, [1, 1, 128]);
            $g = new Graph(['y' => Quantized::linear($weights, 'layer.fc', $x, DType::Float32)]);
            $pb = new Skein\Project(prefer: 'accuracy', backend: $backend);
            $xv = []; for ($i = 0; $i < 128; $i++) $xv[] = sin($i) + 0.5;
            $got = $pb->compute($g, ['x' => F($xv, [1, 1, 128])])[0];
            $got = flat($got->buffer->device->hostAccessible ? $got : $got->to(Buffers\CpuDevice::get()));
            $want = [];
            for ($r = 0; $r < 16; $r++) { $s = 0.0; for ($c = 0; $c < 128; $c++) $s += $w[$r][$c] * $xv[$c]; $want[] = $s; }
            close($got, $want, 1e-4, "zero points: " . json_encode($zp));
        }
        array_map('unlink', glob("$dir/*")); rmdir($dir);
    });
}

t('round 90: byteLength() of a compressed-tensors weight is its stored parts\' bytes (it was null, a TypeError: an AWQ checkpoint with slots: \'auto\' or the Generator\'s batch budget failed to start)', function () {
    $dir = sys_get_temp_dir() . '/bl' . getmypid(); @mkdir($dir);
    [, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, true, 5);
    $w = new Weights($path);
    // packed 16 x 16 Int32, scales 16 x 4 Float32, shape 2 Int64, zero points 2 x 4 Int32
    check($w->byteLength('layer.fc.weight') === 16 * 16 * 4 + 16 * 4 * 4 + 2 * 8 + 2 * 4 * 4, 'bytes: ' . var_export($w->byteLength('layer.fc.weight'), true));
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});

t('round 95: a recipe\'s record w holds a compressed-tensors weight as base.weight_packed, _scale and _zero_point (Weights names it base.weight, its dequantisation: the 27B AWQ recipe multiplied a dense weight the ggml backend could not read)', function () {
    $dir = sys_get_temp_dir() . '/rq' . getmypid(); @mkdir($dir);
    [$wd, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, true, 6);
    file_put_contents("$dir/probe.skein", "skein 1;\nprobe(cfg) => (x, w) => { y: linear4(x, w[\"layer.fc.weight_packed\"], w[\"layer.fc.weight_scale\"], w[\"layer.fc.weight_zero_point\"]) };\n");
    $r = new class(new Weights($path), [], DType::Float32) extends Skein\Recipe {
        public const RECIPE = 'probe.skein';
        public function go(array $t): array { return $this->call('probe', [], $t); }
    };
    $old = Skein\Recipe::$root; Skein\Recipe::$root = $dir;
    try { $o = $r->go(['x' => new Input('x', DType::Float32, [1, 128])])['outputs']; } finally { Skein\Recipe::$root = $old; }
    check($o['y']->op === Skein\Op::MatmulNbits, 'matmul_nbits: ' . $o['y']->op->value);
    $xv = []; for ($i = 0; $i < 128; $i++) $xv[] = sin($i) + 0.5;
    $got = flat((new Skein\Project(prefer: 'accuracy', backend: 'reference'))->compute(new Graph(['y' => $o['y']]), ['x' => F($xv, [1, 128])])[0]);
    $want = []; for ($row = 0; $row < 16; $row++) { $s = 0.0; for ($c = 0; $c < 128; $c++) $s += $wd[$row][$c] * $xv[$c]; $want[] = $s; }
    close($got, $want, 1e-4, 'linear4 of the record');
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});
