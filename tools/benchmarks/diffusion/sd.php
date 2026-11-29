<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* sd.php <model dir> [size=512] [runs=3] [device=ggml-cuda:0] [dtype=f32|f16] [the plugin's options as JSON]: the times of a Stable Diffusion pipeline's parts on a device, each
 * compiled and run once before it is timed: the text encoder of two prompts (1.x), the UNet's noise prediction of a batch of two (what one step of
 * classifier-free guidance costs; XL: with its pooled embedding and time ids), the whole step graph of the pipeline (1.x: the two passes and the
 * DDIM update), the VAE's decoder. Prints the median of the runs in ms and the device memory in use afterwards. dtype: the weights (the
 * activations are Float32). The PyTorch side: sd.py */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\models\StableDiffusion;

[$dir, $size, $runs, $dev, $dt, $opts] = [$argv[1], (int)($argv[2] ?? 512), (int)($argv[3] ?? 3), $argv[4] ?? 'ggml-cuda:0', $argv[5] ?? 'f32', json_decode($argv[6] ?? '{}', true)];
$xl = is_dir("$dir/text_encoder_2");
$p = new Skein\Project(backend: 'ggml', options: ['device' => $dev] + $opts);   // ($opts: the plugin's options as JSON)
$sd = new StableDiffusion($dir, $p, dtype: $dt === 'f16' ? DType::Float16 : DType::Float32);
$host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
$time = function (string $what, callable $f) use ($runs, $host) {
    $t0 = microtime(true);
    $host($f());
    $first = microtime(true) - $t0;
    $ts = [];
    for ($i = 0; $i < $runs; $i++) { $t0 = microtime(true); $host($f()); $ts[] = microtime(true) - $t0; }
    sort($ts);
    printf("%-10s first %8.1f ms, median %8.1f ms (min %.1f, max %.1f)\n", $what, $first * 1e3, $ts[intdiv($runs, 2)] * 1e3, $ts[0] * 1e3, $ts[$runs - 1] * 1e3);
};
$f = fn(float ...$v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [count($v)]);
$lat = intdiv($size, 8);
$x = StableDiffusion::noise([1, 4, $lat, $lat], 1);
$x2 = Buffer::fromString(str_repeat($x->buffer->toString(), 2))->view(DType::Float32, [2, 4, $lat, $lat]);
$cfg = json_decode(file_get_contents("$dir/unet/config.json"), true);
$noise = $sd->noiseGraph($size, $size);
$p->add($noise, name: 'sd.noise');
if (!$xl) {
    $g = $sd->graphs($size, $size);
    foreach (['text', 'unet'] as $n) $p->add($g[$n], name: "sd.$n");
    $ids = array_merge($sd->tokenizer->encode(''), $sd->tokenizer->encode('a red apple on a wooden table, studio photo'));
    $tokens = Buffer::fromString(pack('q*', ...$ids))->view(DType::Int64, [2, 77]);
    $time('text', fn() => $p->compute($g['text'], ['tokens' => $tokens])[0]);
    $h = $host($p->compute($g['text'], ['tokens' => $tokens])[0]);
    $hidden2 = Buffer::fromString($h->buffer->toString())->view(DType::Float32, $h->shape->toArray());
    $time('unet b2', fn() => $p->compute($noise, ['x' => $x2, 't' => $f(961, 961), 'hidden' => $hidden2])[0]);
    [$t, $at, $ap] = $sd->schedule(25)[0];
    $hidden = Buffer::fromString($h->buffer->toString())->view(DType::Float32, [1, ...$h->shape->toArray()]);
    $time('unet step', fn() => $p->compute($g['unet'], ['x' => $x, 'hidden' => $hidden, 't' => $f($t), 'alpha' => $f($at), 'alpha_prev' => $f($ap), 'guidance' => $f(7.5)])[0]);
} else {
    $hidden2 = StableDiffusion::noise([2, 77, (int)$cfg['cross_attention_dim']], 2);
    $emb = StableDiffusion::noise([2, 1280], 3);
    $tid = Buffer::fromString(pack('g*', ...[$size, $size, 0, 0, $size, $size, $size, $size, 0, 0, $size, $size]))->view(DType::Float32, [2, 6]);
    $time('unet b2', fn() => $p->compute($noise, ['x' => $x2, 't' => $f(961, 961), 'hidden' => $hidden2, 'text_embeds' => $emb, 'time_ids' => $tid])[0]);
}
$vae = $sd->vaeGraph($size, $size);
$p->add($vae, name: 'sd.vae');
$time('vae', fn() => $p->compute($vae, ['x' => $x])[0]);
echo trim((string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^' . getmypid() . ',"')), "\n";
