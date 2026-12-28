<?php // SPDX-License-Identifier: MIT OR Apache-2.0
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
    $sd = new StableDiffusion($d, project: P());
    $ids = $sd->tokenizer->encode('a red apple on a wooden table, studio photo');
    check(array_slice($ids, 0, 13) === [49406, 320, 736, 3055, 525, 320, 9057, 2175, 267, 3155, 1125, 49407, 49407] && count($ids) === 77 && $ids[76] === 49407, 'tokens ' . json_encode(array_slice($ids, 0, 13)));
    $s = $sd->schedule(25);
    check(array_column($s, 0) === range(961, 1, -40), 'timesteps ' . json_encode(array_column($s, 0)));
    close([$s[24][2]], [1 - 0.00085], 1e-6, 'the last step goes to the first alpha (set_alpha_to_one false)');
    $emb = P()->compute($sd->graphs(64, 64)['text'], ['tokens' => Buffers\Buffer::fromString(pack('q*', ...$sd->tokenizer->encode(''), ...$ids))->view(Buffers\DType::Int64, [2, 77])])[0];
    $e = $emb->jsonSerialize()[1];
    close(array_merge(...array_map(fn($i) => array_slice($e[$i], 0, 4), [0, 5, 11, 40])), [
        -0.3883766, 0.0229435, -0.0521966, -0.1840608, -0.6698817, 0.6586233, 0.4036673, -1.0222626,
        0.9109761, -0.2588840, -0.4177747, -1.1626546, 0.9472134, 0.4562244, -0.5268186, -0.9741687], 1e-4, 'the prompt\'s hidden states');
});

/* the whole pipeline, small (128 x 128, DDIM 4 steps, guidance 7.5, diffusers' starting latents): the image against diffusers' on every ggml
 * device (round 55). The tolerance is of the image (-1 .. 1): a mean difference below 1e-3 and none above 0.01. Round 59: ggml-cuda was mean
 * 0.018, largest 0.3 (blamed on its flash attention; it was its products: TF32 where Float32 was asked, the device's products measured as
 * Float32 by a probe that could not see TF32); now every device on the 3090 and the Mac mean 3e-5 to 4e-5, largest below 7e-4 */
t('models: Stable Diffusion (bk-sdm-tiny) generates diffusers\' image (128 x 128, 4 steps) on every ggml device', function () {
    $d = getenv('SD_DIR') ?: '';
    if (!is_file("$d/model_index.json")) { echo "     (skipped: set SD_DIR)\n"; return; }
    $devs = Skein\backends()['ggml'] ?? [];
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    ini_set('memory_limit', '-1');
    $ref = new Skein\safetensors\Weights(__DIR__ . '/data/sd-bk-tiny-128-4.safetensors');
    $want = unpack('g*', $ref->get('image')->buffer->toString());
    foreach ($devs as $dev) {
        $t0 = microtime(true);
        $sd = new StableDiffusion($d, project: P(), settings: ['backend' => 'ggml', 'options' => ['device' => $dev]]);
        $run = function () use ($sd, $ref) {
            $img = $sd->generate('a red apple on a wooden table, studio photo', 4, 7.5, $ref->get('lat0'), height: 128, width: 128);
            $t = $img->buffer->device->hostAccessible ? $img : $img->to(Buffers\CpuDevice::get());
            return unpack('g*', $t->buffer->toString());
        };
        $got = $run();
        $t1 = microtime(true);
        $again = $run();   // (round 84: the time of a second image, compiled and on the device: the first's varies by a second from run to run)
        $t2 = microtime(true);
        check($again === $got, "$dev: a second image of the same latents differs from the first");
        $mx = 0; $sum = 0;
        foreach ($want as $i => $w) { $e = abs($got[$i] - $w); $mx = max($mx, $e); $sum += $e; }
        $mean = $sum / count($want);
        printf("     %s: %.1f s, again %.2f s, largest difference %.3g, mean %.3g\n", $dev, $t1 - $t0, $t2 - $t1, $mx, $mean);
        check(count($got) === count($want) && $mean < 1e-3 && $mx < 0.01, "$dev: the image differs from diffusers' (largest $mx, mean $mean)");
    }
});

/* round 58: fibers generating at once with the same graphs: their denoising steps coalesce (the unet graph's rows: each its own step, prompt and
 * guidance; the pair of classifier-free guidance inside each row), and each image is the one it is alone: a mean difference below 2e-3, none
 * above 0.05; and each device's solo image is the CPU's (mean below 1e-3). Round 59 (ggml-cuda's products Float32 again): the CPU within 2.3e-3
 * of its solo (mean 1e-4), ggml-cuda within 6.5e-3 (mean 3.5e-4), its solo images 2e-5 to 8e-5 from the CPU's (round 58: 0.09, and the test
 * had to allow it) */
t('models: Stable Diffusion (bk-sdm-tiny): three fibers generating at once (other prompts, guidance and step counts) coalesce into fewer UNet runs, and each image is its solo generation', function () {
    $d = getenv('SD_DIR') ?: '';
    if (!is_file("$d/model_index.json")) { echo "     (skipped: set SD_DIR)\n"; return; }
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($x) => !str_starts_with($x, 'ggml-rpc')));
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    ini_set('memory_limit', '-1');
    $cpuSolo = null;
    foreach (array_unique([...array_slice(array_filter($devs, fn($x) => str_starts_with($x, 'ggml-cpu')), 0, 1), $devs[0]]) as $dev) {
        $pr = new Skein\Project(prefer: 'accuracy', deterministic: false, backend: 'ggml', options: ['device' => $dev], batching: 'dynamic', maxBatch: 8);
        $sd = new StableDiffusion($d, $pr);
        $graphs = $sd->graphs(64, 64);
        $jobs = [['a red apple on a wooden table', 4, 7.5, 1], ['a blue car in the rain', 3, 5.0, 2], ['a green forest at dawn', 5, 9.0, 3]];
        $gen = fn(array $j) => $sd->generate($j[0], $j[1], $j[2], seed: $j[3], height: 64, width: 64, graphs: $graphs);
        $host = fn($t) => unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString());
        $counts = fn() => $pr->stats($graphs['unet'])['batching'];
        $c0 = $counts();
        $solo = array_map(fn($j) => $host($gen($j)), $jobs);
        $c1 = $counts();
        $cpuSolo ??= str_starts_with($dev, 'ggml-cpu') ? $solo : null;
        [$res] = run_fibers(array_map(fn($j) => fn() => $host($gen($j)), $jobs));
        $c2 = $counts();
        $steps = array_sum(array_column($jobs, 1));
        $runs = fn($a, $b) => ($b['coalesced_runs'] - $a['coalesced_runs']) + $steps - ($b['coalesced_calls'] - $a['coalesced_calls']);
        printf("     %s: UNet runs alone %d, at once %d (%d steps)\n", $dev, $runs($c0, $c1), $runs($c1, $c2), $steps);
        check($runs($c0, $c1) === $steps && $runs($c1, $c2) < $steps, "$dev: runs alone {$runs($c0, $c1)}, at once {$runs($c1, $c2)}, of $steps steps");
        foreach ($jobs as $k => $j) {
            $mx = 0; $sum = 0;
            foreach ($solo[$k] as $i => $w) { $e = abs($res[$k][$i] - $w); $mx = max($mx, $e); $sum += $e; }
            $mean = $sum / count($solo[$k]);
            $own = 0.0;   /* (how far the device's solo image is from the CPU's) */
            if ($cpuSolo !== null && $cpuSolo !== $solo) { foreach ($solo[$k] as $i => $w) $own += abs($w - $cpuSolo[$k][$i]); $own /= count($solo[$k]); }
            printf("     %s: image %d (\"%s\", %d steps, guidance %.1f): largest difference to its solo %.3g, mean %.3g (its solo to the CPU's: mean %.3g)\n", $dev, $k, $j[0], $j[1], $j[2], $mx, $mean, $own);
            check($mean < 2e-3 && $mx < 0.05, "$dev: image $k differs from its solo generation (largest $mx, mean $mean)");
            check($own < 1e-3, "$dev: image $k alone differs from the CPU's (mean $own)");
        }
    }
});

/* (issue #19, regression) a checkpoint whose text encoder is Float16 (a diffusers fp16 variant, as the Hub serves SkeinApp): the encoder's result is
 * Float16, and generate() viewed its bytes as Float32 ("extends beyond the end of the buffer"). Now read in its dtype and given to the UNet as
 * Float32. The fp16 text encoder is written here from bk-sdm-tiny's (the other parts linked); the image is diffusers' within what Float16 changes.
 * (compiler 4) Its weights Float16 at the default precision: the Float16 kernels (autocast's lower dtype follows the model's weights, as torch's
 * float16 model computes in float16); the same model's Float32 weights: BFloat16, at torch's BFloat16 error */
t('models: Stable Diffusion (bk-sdm-tiny) with a Float16 text encoder generates, its Float16 result read as what it is (regression #19)', function () {
    $d = getenv('SD_DIR') ?: '';
    if (!is_file("$d/model_index.json")) { echo "     (skipped: set SD_DIR)\n"; return; }
    $dev = null;
    foreach (Skein\backends()['ggml'] ?? [] as $x) if (!str_starts_with($x, 'ggml-rpc')) { $dev ??= $x; if (!str_starts_with($x, 'ggml-cpu')) { $dev = $x; break; } }
    if ($dev === null) { echo "     (skipped: no ggml device)\n"; return; }
    $tmp = sys_get_temp_dir() . '/skein-sd-fp16-' . getmypid();
    @mkdir("$tmp/text_encoder", 0777, true);
    foreach (['unet', 'vae', 'tokenizer', 'scheduler', 'model_index.json'] as $f) @symlink("$d/$f", "$tmp/$f");
    copy("$d/text_encoder/config.json", "$tmp/text_encoder/config.json");
    try {
        $te = new Skein\safetensors\Weights("$d/text_encoder/model.safetensors");
        $half = [];
        foreach ($te->names() as $n) $half[$n] = (new Skein\Cast($te->get($n), Buffers\DType::Float16))->compute();
        Skein\safetensors\save($half, "$tmp/text_encoder/model.fp16.safetensors");
        unset($half, $te);
        $ref = new Skein\safetensors\Weights(__DIR__ . '/data/sd-bk-tiny-128-4.safetensors');
        $want = unpack('g*', $ref->get('image')->buffer->toString());
        $sd = new StableDiffusion($tmp, new Skein\Project(backend: 'ggml', options: ['device' => $dev]), dtype: Buffers\DType::Float16);
        $img = $sd->generate('a red apple on a wooden table, studio photo', 4, 7.5, $ref->get('lat0'), height: 128, width: 128);
        $got = unpack('g*', ($img->buffer->device->hostAccessible ? $img : $img->to(Buffers\CpuDevice::get()))->buffer->toString());
        $sum = 0;
        foreach ($want as $i => $w) $sum += abs($got[$i] - $w);
        $mean = $sum / count($want);
        printf("     %s: mean difference to diffusers' image %.3g\n", $dev, $mean);
        check(count($got) === count($want) && $mean < 0.03, "$dev: the image (mean difference $mean)");
        /* (compiler 4) Float32 weights at the default precision: autocast's lower dtype is BFloat16 (libskein's sk_low_dtype(); with the Float16
         * weights above it is Float16, the Float16 kernels), attention BFloat16 as flash. Its bound is 1.5 times torch's CUDA autocast BFloat16 on the
         * same setup (diffusers 0.31, compiler4/scratch/sd/torch_sd.py on black: 0.105, float32 0.0089, float16 weights 0.0151): 0.158 */
        $sd32 = new StableDiffusion($d, new Skein\Project(backend: 'ggml', options: ['device' => $dev]));
        $img = $sd32->generate('a red apple on a wooden table, studio photo', 4, 7.5, $ref->get('lat0'), height: 128, width: 128);
        $got = unpack('g*', ($img->buffer->device->hostAccessible ? $img : $img->to(Buffers\CpuDevice::get()))->buffer->toString());
        $sum = 0;
        foreach ($want as $i => $w) $sum += abs($got[$i] - $w);
        $mean = $sum / count($want);
        printf("     %s: Float32 weights, BFloat16 autocast: mean difference to diffusers' image %.3g\n", $dev, $mean);
        check(count($got) === count($want) && $mean < 0.158, "$dev: the image of Float32 weights at the default precision (mean difference $mean)");
    } finally {
        @unlink("$tmp/text_encoder/model.fp16.safetensors"); @unlink("$tmp/text_encoder/config.json"); @rmdir("$tmp/text_encoder");
        foreach (['unet', 'vae', 'tokenizer', 'scheduler', 'model_index.json'] as $f) @unlink("$tmp/$f");
        @rmdir($tmp);
    }
});
