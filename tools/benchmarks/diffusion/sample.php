<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* sample.php <model dir> [steps=20] [size=512] [device=ggml-cuda:0] [options A as JSON={}] [options B as JSON={"f16_sums":"on"}]:
 * one image (a fixed prompt and seed, Float16 weights) under the plugin's options A and under B, and how far B's is from A's: the PSNR (of
 * values in -1 .. 1), the largest and the mean difference. For a kernel variant with a looser contract: does a whole sampling run drift? */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\DType;
use Skein\models\StableDiffusion;

ini_set('memory_limit', '-1');
[$dir, $steps, $size, $dev, $a, $b] = [$argv[1], (int)($argv[2] ?? 20), (int)($argv[3] ?? 512), $argv[4] ?? 'ggml-cuda:0', json_decode($argv[5] ?? '{}', true), json_decode($argv[6] ?? '{"f16_sums":"on"}', true)];
$img = [];
foreach ([$a, $b] as $i => $opts) {
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $dev] + $opts);
    $sd = new StableDiffusion($dir, $p, dtype: DType::Float16);
    $t = microtime(true);
    $x = $sd->generate('a red apple on a wooden table, studio photo', steps: $steps, guidance: 7.5, height: $size, width: $size, seed: 1);
    printf("%-28s %d steps at %d x %d: %.2f s\n", json_encode($opts), $steps, $size, $size, microtime(true) - $t);
    $x = $x->buffer->device->hostAccessible ? $x : $x->to(Buffers\CpuDevice::get());
    $img[$i] = unpack('g*', $x->buffer->toString());
    if ($out = getenv('SAMPLE_PNG')) StableDiffusion::savePng($x, "$out-$i.png");
    unset($sd, $p);
}
$se = 0.0; $mx = 0.0; $sum = 0.0;
foreach ($img[0] as $k => $v) { $d = abs($v - $img[1][$k]); $se += $d * $d; $sum += $d; $mx = max($mx, $d); }
$n = count($img[0]);
printf("B against A: PSNR %.1f dB, largest difference %.3g, mean %.3g (%d values)\n", $se > 0 ? 10 * log10(4.0 / ($se / $n)) : INF, $mx, $sum / $n, $n);
