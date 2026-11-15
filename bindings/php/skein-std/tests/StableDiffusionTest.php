<?php
use Skein\models\StableDiffusion;
use function Skein\safetensors\open;

t('safetensors: a file whose data starts at an offset its dtype is not aligned to (the bk-sdm-tiny text encoder\'s header leaves its Float32 data at offset 3)', function () {
    $f = sys_get_temp_dir() . '/bst-misaligned' . getmypid() . '.safetensors';
    $h = json_encode(['x' => ['dtype' => 'F32', 'shape' => [2, 2], 'data_offsets' => [0, 16]]]) . '   ';
    while ((8 + strlen($h)) % 4 !== 3) $h .= ' ';
    file_put_contents($f, pack('P', strlen($h)) . $h . pack('g*', 1.5, -2, 3.25, 4));
    try {
        close(flat(open($f)->get('x')), [1.5, -2, 3.25, 4]);
    } finally { unlink($f); }
});

/* nota-ai/bk-sdm-tiny (CreativeML OpenRAIL-M), the values from diffusers 0.43 on the CPU (runs/r53/sd/reference.py) */
t('models: Stable Diffusion (bk-sdm-tiny): the CLIP tokenizer, the DDIM schedule and the text encoder agree with diffusers', function () {
    $d = getenv('SD_DIR') ?: '';
    if (!is_file("$d/model_index.json")) { echo "     (skipped: set SD_DIR)\n"; return; }
    ini_set('memory_limit', '-1');   // (the text encoder's file is misaligned: its weights are copied, into PHP's memory)
    $sd = new StableDiffusion($d);
    $ids = $sd->tokenizer->encode('a red apple on a wooden table, studio photo');
    check(array_slice($ids, 0, 13) === [49406, 320, 736, 3055, 525, 320, 9057, 2175, 267, 3155, 1125, 49407, 49407] && count($ids) === 77 && $ids[76] === 49407, 'tokens ' . json_encode(array_slice($ids, 0, 13)));
    $s = $sd->schedule(25);
    check(array_column($s, 0) === range(961, 1, -40), 'timesteps ' . json_encode(array_column($s, 0)));
    close([$s[24][2]], [1 - 0.00085], 1e-6, 'the last step goes to the first alpha (set_alpha_to_one false)');
    $emb = $sd->graphs(64, 64)['text']->compute(['tokens' => Buffers\Buffer::fromString(pack('q*', ...$sd->tokenizer->encode(''), ...$ids))->view(Buffers\DType::Int64, [2, 77])])[0];
    $e = $emb->jsonSerialize()[1];
    close(array_merge(...array_map(fn($i) => array_slice($e[$i], 0, 4), [0, 5, 11, 40])), [
        -0.3883766, 0.0229435, -0.0521966, -0.1840608, -0.6698817, 0.6586233, 0.4036673, -1.0222626,
        0.9109761, -0.2588840, -0.4177747, -1.1626546, 0.9472134, 0.4562244, -0.5268186, -0.9741687], 1e-4, 'the prompt\'s hidden states');
});

/* the whole pipeline, small (128 x 128, DDIM 4 steps, guidance 7.5, diffusers' starting latents): the image against diffusers' on every ggml
 * device (round 55). The tolerance is of the image (-1 .. 1), a mean difference below 0.03 and none above 0.5: ggml-cuda's flash attention
 * stages keys and values as Float16 (mean 0.013, largest 0.18 there); ggml-vulkan and ggml-cpu: mean 4e-5 (round 55, the 3090) */
t('models: Stable Diffusion (bk-sdm-tiny) generates diffusers\' image (128 x 128, 4 steps) on every ggml device', function () {
    $d = getenv('SD_DIR') ?: '';
    if (!is_file("$d/model_index.json")) { echo "     (skipped: set SD_DIR)\n"; return; }
    $devs = Skein\backends()['ggml'] ?? [];
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    ini_set('memory_limit', '-1');
    $sd = new StableDiffusion($d);
    $ref = new Skein\safetensors\Weights(__DIR__ . '/data/sd-bk-tiny-128-4.safetensors');
    $want = unpack('g*', $ref->get('image')->buffer->toString());
    foreach ($devs as $dev) {
        $t0 = microtime(true);
        $img = $sd->generate('a red apple on a wooden table, studio photo', 4, 7.5, $ref->get('lat0'), height: 128, width: 128,
            place: fn($g, $n) => $g->withBackend('ggml', ['device' => $dev]));
        $t = $img->buffer->device->hostAccessible ? $img : $img->to(Buffers\CpuDevice::get());
        $got = unpack('g*', $t->buffer->toString());
        $mx = 0; $sum = 0;
        foreach ($want as $i => $w) { $e = abs($got[$i] - $w); $mx = max($mx, $e); $sum += $e; }
        $mean = $sum / count($want);
        printf("     %s: %.1f s, largest difference %.3g, mean %.3g\n", $dev, microtime(true) - $t0, $mx, $mean);
        check(count($got) === count($want) && $mean < 0.03 && $mx < 0.5, "$dev: the image differs from diffusers' (largest $mx, mean $mean)");
    }
});
