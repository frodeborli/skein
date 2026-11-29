<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* ops.php [filter] [device=ggml-cuda:0] [weights=f32|f16|bf16] [the plugin's options as JSON, e.g. {"conv2d_kernel":"gemm"}]: the time of single operations at the shapes of diffusion models (Stable Diffusion
 * 1.5 and XL UNets at 512 and 1024, the VAE's decoder), each a graph of its own on the device, run 3 times before 20 timed runs (the median,
 * ms), its input on the device. The result's first value is read back after each run (the run is over: the stream waited for). The PyTorch side, same names: ops.py */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Attention, Cast, Conv2d, Gelu, Graph, GroupNorm, Input, LayerNorm, MatMul, Permute, Reshape, Silu, Slice};
use Skein\nn\functional\UpsampleNearest2d;

[$filter, $dev, $wd, $opts] = [$argv[1] ?? '', $argv[2] ?? 'ggml-cuda:0', $argv[3] ?? 'f32', json_decode($argv[4] ?? '{}', true)];
$wdt = ['f32' => DType::Float32, 'f16' => DType::Float16, 'bf16' => DType::BFloat16][$wd];
function rnd(array $s, float $scale = 1.0): Tensor
{
    $n = (int)array_product($s);
    $block = '';
    for ($i = 0; $i < 4096; $i++) $block .= pack('g', (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale);
    return Buffer::fromString(substr(str_repeat($block, intdiv($n, 4096) + 1), 0, 4 * $n))->view(DType::Float32, $s);
}
$w = fn(array $s, float $scale) => $wdt === DType::Float32 ? rnd($s, $scale) : (new Cast(rnd($s, $scale), $wdt))->compute();
$cases = [];
$conv = function (string $name, int $n, int $c, int $o, int $hw, int $k, int $stride = 1) use (&$cases, $w) {
    $cases["conv{$k}x{$k}" . ($stride > 1 ? "s$stride" : '') . " $name [$n, $c->$o, $hw, $hw]"] = [[$n, $c, $hw, $hw], fn($x) => new Conv2d($x, $w([$o, $c, $k, $k], 1 / sqrt($c * $k * $k)), rnd([$o]), $stride, intdiv($k, 2))];
};
$gn = function (string $name, int $n, int $c, int $hw) use (&$cases) {
    $cases["group_norm+silu $name [$n, $c, $hw, $hw]"] = [[$n, $c, $hw, $hw], fn($x) => new Silu(new GroupNorm($x, 32, rnd([$c]), rnd([$c]), 1e-5))];
};
$attn = function (string $name, int $n, int $heads, int $t, int $s, int $d) use (&$cases) {
    $cases["attention $name [$n, $heads heads, $t x $s, $d]"] = [[$n, $heads, $t, $d], fn($q) => new Attention($q, $s === $t ? $q : rnd([$n, $heads, $s, $d]), $s === $t ? $q : rnd([$n, $heads, $s, $d]))];
};
foreach ([['sd15', 2, 320, 64], ['sd15', 2, 640, 32], ['sd15', 2, 1280, 16], ['sd15', 2, 1280, 8], ['sdxl', 2, 320, 128], ['sdxl', 2, 640, 64], ['sdxl', 2, 1280, 32],
          ['vae', 1, 512, 64], ['vae', 1, 512, 128], ['vae', 1, 512, 256], ['vae', 1, 256, 512], ['vae', 1, 128, 512], ['vae', 1, 128, 1024], ['vae', 1, 256, 1024]] as [$m, $n, $c, $hw]) {
    $conv($m, $n, $c, $c, $hw, 3);
    $gn($m, $n, $c, $hw);
}
$conv('sd15 up', 2, 960, 320, 64, 3); $conv('sd15 shortcut', 2, 960, 320, 64, 1); $conv('sdxl up', 2, 960, 320, 128, 3); $conv('sdxl down', 2, 320, 320, 128, 3, 2); $conv('sdxl 1x1', 2, 1920, 640, 64, 1);
$conv('sd15 in', 2, 4, 320, 64, 3); $conv('vae out', 1, 128, 3, 1024, 3);
$attn('sd15 self', 2, 8, 4096, 4096, 40); $attn('sd15 self', 2, 8, 1024, 1024, 80); $attn('sd15 self', 2, 8, 256, 256, 160); $attn('sd15 cross', 2, 8, 4096, 77, 40);
$attn('sdxl self', 2, 10, 4096, 4096, 64); $attn('sdxl self', 2, 20, 1024, 1024, 64); $attn('sdxl cross', 2, 10, 4096, 77, 64); $attn('sdxl cross', 2, 20, 1024, 77, 64);
$attn('vae self', 1, 1, 4096, 4096, 512); $attn('vae self', 1, 1, 16384, 16384, 512);
foreach ([['sd15', 2, 320, 64], ['sdxl', 2, 640, 64], ['vae', 1, 512, 256], ['vae', 1, 256, 512]] as [$m, $n, $c, $hw])
    $cases["upsample x2 $m [$n, $c, $hw, $hw]"] = [[$n, $c, $hw, $hw], fn($x) => new UpsampleNearest2d($x, 2)];
foreach ([['sd15', 2, 4096, 320], ['sdxl', 2, 4096, 640], ['sdxl', 2, 1024, 1280]] as [$m, $n, $t, $c]) {
    $cases["layer_norm $m [$n, $t, $c]"] = [[$n, $t, $c], fn($x) => new LayerNorm($x, rnd([$c]), rnd([$c]), 1e-5)];
    $cases["linear $m [$n, $t, $c->$c]"] = [[$n, $t, $c], fn($x) => new MatMul($x, new Permute($w([$c, $c], 1 / sqrt($c)), [1, 0])) + rnd([$c])];
    $cases["geglu $m [$n, $t, $c->" . 4 * $c . ']'] = [[$n, $t, $c], function ($x) use ($w, $c) {
        $f = new MatMul($x, new Permute($w([8 * $c, $c], 1 / sqrt($c)), [1, 0])) + rnd([8 * $c]);
        return new Slice($f, [[null, null], [null, null], [0, 4 * $c]]) * new Gelu(new Slice($f, [[null, null], [null, null], [4 * $c, 8 * $c]]));
    }];
}
$p = $opts ? new Skein\Project(backend: 'ggml', options: ['device' => $dev] + $opts) : new Skein\Project("ggml:$dev");
$device = new Skein\ggml\Device($dev);
printf("%-52s %10s\n", "operation ($dev, weights $wd" . ($opts ? ', ' . json_encode($opts) : '') . ')', 'median ms');
foreach ($cases as $name => [$shape, $build]) {
    if ($filter !== '' && !preg_match("/$filter/", $name)) continue;
    mt_srand(7);
    $in = new Input('x', DType::Float32, $shape);
    $y = $build($in);
    $g = new Graph(['y' => new Slice(new Reshape($y, [-1]), [[0, 1]])]);
    $x = rnd($shape)->to($device);   /* (on the device: the run does not upload it) */
    try {
        $run = function () use ($p, $g, $x) { $t = $p->compute($g, ['x' => $x])[0]; return ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray(); };
        for ($i = 0; $i < 3; $i++) $run();
        $ts = [];
        for ($i = 0; $i < 20; $i++) { $t0 = hrtime(true); $run(); $ts[] = (hrtime(true) - $t0) / 1e6; }
        sort($ts);
        printf("%-52s %10.3f\n", $name, $ts[10]);
    } catch (Throwable $e) { printf("%-52s %s\n", $name, substr(get_class($e) . ': ' . $e->getMessage(), 0, 160)); }
    unset($g, $y, $run);
    gc_collect_cycles();
}
