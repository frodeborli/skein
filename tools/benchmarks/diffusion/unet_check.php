<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* unet_check.php <model dir> <ref.safetensors> [size=512] [device=ggml-cuda:0] [dtype=f32|f16] [prefer=speed|balance|accuracy]: Skein's UNet noise
 * prediction and VAE decode of unet_ref.py's inputs against diffusers' results: the largest and the mean absolute difference, and the results' scale */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\DType;

[$dir, $ref, $size, $dev, $dt, $prefer, $opts] = [$argv[1], $argv[2], (int)($argv[3] ?? 512), $argv[4] ?? 'ggml-cuda:0', $argv[5] ?? 'f32', $argv[6] ?? 'speed', json_decode($argv[7] ?? '{}', true)];
$r = new Skein\safetensors\Weights($ref);
$p = new Skein\Project(backend: 'ggml', options: ['device' => $dev] + $opts, prefer: $prefer);   // ($opts: the plugin's options as JSON, e.g. {"f16_sums":"on"})
$sd = new Skein\models\StableDiffusion($dir, $p, dtype: $dt === 'f16' ? DType::Float16 : DType::Float32);
$flat = fn($t) => unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString());
$cmp = function (string $what, array $got, array $want) {
    $mx = 0; $sum = 0; $scale = 0;
    foreach ($want as $i => $w) { $e = abs($got[$i] - $w); $mx = max($mx, $e); $sum += $e; $scale += abs($w); }
    printf("%-6s largest difference %.3g, mean %.3g (mean |value| %.3g, %d values)%s\n", $what, $mx, $sum / count($want), $scale / count($want), count($want), is_nan($sum) ? ' NaN' : '');
};
$in = [];
foreach (['x', 't', 'hidden', 'text_embeds', 'time_ids'] as $k) if ($r->has($k)) $in[$k] = $r->get($k);
$g = $sd->noiseGraph($size, $size);
$p->add($g, name: 'sd.noise');
$cmp('unet', $flat($p->compute($g, $in)[0]), $flat($r->get('noise')));
$v = $sd->vaeGraph($size, $size);
$p->add($v, name: 'sd.vae');
$cmp('vae', $flat($p->compute($v, ['x' => $r->get('z')])[0]), $flat($r->get('image')));
