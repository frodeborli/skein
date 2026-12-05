<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\models\{Generator, QwenVision};
use Skein\vision\Image;

/* (widen round 1) tests/data/qwen3_5-vl-tiny: a random Qwen3_5ForConditionalGeneration and transformers' values on one 30 x 45 image
 * (tests/tools/make_tiny_vl.py: resized to 16 x 24, 4 x 6 patches of 4 x 4 pixels, 6 image tokens) */
function vl_tiny(): array
{
    $d = __DIR__ . '/data/qwen3_5-vl-tiny';
    $ref = new Skein\safetensors\Weights("$d/expected.safetensors");
    $g = fn(string $n) => flat($ref->get($n));
    return [$d, $ref, $g];
}

t('vision: Image::resize() is torchvision\'s antialiased bicubic of a UInt8 image (each pass rounded); Image::weights() sums to 1 per row', function () {
    $w = Image::weights(45, 24);
    foreach (array_chunk(flat($w), 45) as $i => $row) close([array_sum($row)], [1.0], 1e-4, "row $i");   // (the fixed-point rounding of the weights)
    [$d, $ref, $g] = vl_tiny();
    $img = new Image($ref->get('image'));
    check($img->height === 30 && $img->width === 45, 'the stored image is 30 x 45');
    $vis = new QwenVision($d, dtype: DType::Float32, project: P());
    check($vis->size(30, 45) === [16, 24], 'smart_resize: ' . json_encode($vis->size(30, 45)));
    [$px, $grid] = $vis->preprocess($img);
    check($grid === [1, 4, 6], 'grid ' . json_encode($grid));
    $want = $g('pixel_values');
    $got = flat($px);
    $off = 0;
    foreach ($want as $i => $v) if (abs($got[$i] - $v) > 1e-6) $off++;
    check($off === 0, "$off of " . count($want) . ' patch values differ from transformers\' (one level is ' . (1 / 127.5) . ')');
});

t('vision: the Qwen3.5 vision tower (QwenVision::encode()) gives transformers\' embeddings, on the reference backend and every ggml device', function () {
    [$d, $ref, $g] = vl_tiny();
    $want = $g('vision_embeds');
    $projects = ['reference' => P()];
    foreach (Skein\backends()['ggml'] ?? [] as $dev) $projects[$dev] = new Skein\Project("ggml:$dev", prefer: 'accuracy');
    foreach ($projects as $name => $p) {
        $vis = new QwenVision($d, dtype: DType::Float32, project: $p);
        $e = $vis->encode($ref->get('pixel_values'), $g('grid_thw'));
        check($e->shape->toArray() === [6, 64], "$name: shape " . json_encode($e->shape->toArray()));
        close(flat($e), $want, 1e-4, "$name: the embeddings");
        close(flat($vis->encode(new Image($ref->get('image')))), $want, 1e-4, "$name: from the image");
    }
});

t('vision: QwenVision::prompt() expands <|image_pad|> to the image\'s tokens with transformers\' M-RoPE positions; shift() moves the gap to the front', function () {
    [$d, $ref, $g] = vl_tiny();
    $vis = new QwenVision($d, dtype: DType::Float32, project: P());
    $p = $vis->prompt([5, 9, 122, 120, 123, 17, 33, 64], [[$ref->get('pixel_values'), $g('grid_thw')]]);
    check($p->ids === $g('input_ids'), 'ids ' . json_encode($p->ids));
    check($p->positions === array_chunk($g('positions'), count($p->ids)), 'positions ' . json_encode($p->positions));
    check($p->headLength() === 9, 'head ' . $p->headLength());
    check($p->shift() === 3, 'shift ' . $p->shift());   // 6 tokens, the text after them 3 on (the larger side, 3 blocks)
    try { $vis->prompt([5, 120, 120], [[$ref->get('pixel_values'), $g('grid_thw')]]); check(false, 'no error'); }
    catch (ValueError $e) { check(str_contains($e->getMessage(), '2 <|image_pad|>'), $e->getMessage()); }
});

t('vision: the Generator with a MultimodalPrompt: transformers\' last logits and greedy tokens (reference backend, every ggml device); Qwen3_5::mropeDecoder() with text positions is decoder()', function () {
    [$d, $ref, $g] = vl_tiny();
    $backends = ['reference' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $dev) $backends[$dev] = 'ggml';
    $ids = [5, 9, 122, 120, 123, 17, 33, 64];
    foreach ($backends as $dev => $b) {
        $p = $b === 'reference' ? P() : new Skein\Project("ggml:$dev", prefer: 'accuracy');
        $vis = new QwenVision($d, dtype: DType::Float32, project: $p);
        $model = Skein\models\load($d, DType::Float32, project: $p);
        $gen = new Generator($model, 64, $b === 'reference' ? ['backend' => 'reference'] : ['device' => $dev]);
        foreach ($gen->generate($vis->prompt(array_slice($ids, 0, -1), [new Image($ref->get('image'))]), 0) as $_) {}
        $gen->step(64, true);
        close(flat($gen->logits()), $g('logits_last'), $b === 'ggml' ? 2e-3 : 2e-4, "$dev: the last logits");   // (ModelsTest's tolerances of qwen3_5-tiny)
        $gen->reset();
        $toks = iterator_to_array($gen->generate($vis->prompt($ids, [new Image($ref->get('image'))]), 6), false);
        check($toks === $g('tokens'), "$dev: tokens " . json_encode($toks) . ' instead of ' . json_encode($g('tokens')));
        // a prompt without images through mropeDecoder() (all three components the position): the logits of decoder()
        $gen->reset();
        foreach ($gen->generate(new Skein\models\MultimodalPrompt([5, 9, 7, 3], [[0, $p->compute(new Skein\Take($model->weights->get('model.language_model.embed_tokens.weight'), I([5, 9, 7])))->convert(DType::Float32)]], [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]), 0) as $_) {}
        $gen->step(11, true);
        $a = flat($gen->logits());
        $gen->reset();
        foreach ($gen->generate([5, 9, 7, 3], 0) as $_) {}
        $gen->step(11, true);
        close($a, flat($gen->logits()), 1e-5, "$dev: mropeDecoder() against decoder()");
    }
});

/* (widen round 3) a sequence continued by a second MultimodalPrompt: its positions follow the first prompt's as transformers' get_rope_index puts
 * them over the whole sequence (the second image's gap after that image). Before, the second prompt was moved by its own gap as a whole, so all of
 * it sat that many positions too far from the first prompt's tokens. */
t('vision: a sequence continued by a second prompt with an image has the positions of the two prompts as one (two turns with an image each, as one prompt; reference backend, every ggml device)', function () {
    [$d, $ref, $g] = vl_tiny();
    $backends = ['reference' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $dev) $backends[$dev] = 'ggml';
    $a = [5, 9, 122, 120, 123, 17];
    $b = [33, 122, 120, 123, 64, 11, 7];
    $img = new Image($ref->get('image'));
    foreach ($backends as $dev => $be) {
        $p = $be === 'reference' ? P() : new Skein\Project("ggml:$dev", prefer: 'accuracy');
        $vis = new QwenVision($d, dtype: DType::Float32, project: $p);
        $gen = new Generator(Skein\models\load($d, DType::Float32, project: $p), 64, $be === 'reference' ? ['backend' => 'reference'] : ['device' => $dev]);
        $logits = function (array $prompts) use ($gen) {
            $gen->reset();
            foreach ($prompts as $pr) foreach ($gen->generate($pr, 0) as $_) {}
            $gen->step(13, true);
            $l = flat($gen->logits());
            $gen->step(21, true);   // (and a token after: the positions of the generated tokens too)
            return [$l, flat($gen->logits())];
        };
        $one = $logits([$vis->prompt([...$a, ...$b], [$img, $img])]);
        $two = $logits([$vis->prompt($a, [$img]), $vis->prompt($b, [$img])]);
        $tol = $be === 'ggml' ? 2e-3 : 1e-5;
        close($two[0], $one[0], $tol, "$dev: the logits after the second prompt");
        close($two[1], $one[1], $tol, "$dev: the logits of the token after");
        // and a text-only turn after an image turn: the text continues where the image prompt's positions left off
        $one = $logits([$vis->prompt([...$a, 33, 64], [$img])]);
        $two = $logits([$vis->prompt($a, [$img]), [33, 64]]);
        close($two[0], $one[0], $tol, "$dev: a text prompt after an image prompt");
    }
});

t('vision: a prompt that ends with an image is refused with the reason', function () {
    [$d, $ref, $g] = vl_tiny();
    $vis = new QwenVision($d, dtype: DType::Float32, project: P());
    $gen = new Generator(Skein\models\load($d, DType::Float32, project: P()), 64, ['backend' => 'reference']);
    try { foreach ($gen->generate($vis->prompt([5, 120], [[$ref->get('pixel_values'), $g('grid_thw')]]), 2) as $_) {} check(false, 'no error'); }
    catch (InvalidArgumentException $e) { check(str_contains($e->getMessage(), 'ends with an image'), $e->getMessage()); }
});

t('vision: Image::fromPng() (load() without ext-imagick and ext-gd) decodes RGB, RGBA (alpha dropped), palette and grey PNGs as PIL does', function () {
    $d = __DIR__ . '/data/vision';
    foreach (['circle' => 'circle', 'circle-rgba' => 'circle', 'circle-palette' => 'circle-palette', 'circle-grey' => 'circle-grey'] as $png => $rgb) {
        $img = Image::fromPng(file_get_contents("$d/$png.png"));
        check($img->width === 96 && $img->height === 64, "$png: {$img->width} x {$img->height}");
        check($img->pixels->buffer->toString() === file_get_contents("$d/$rgb.rgb"), "$png: the pixels differ from PIL's");
    }
    check(Image::load("$d/circle.png")->pixels->buffer->toString() === file_get_contents("$d/circle.rgb"), 'load()');
});

t('vision: QwenVision reads llama.cpp\'s mmproj file (convert_hf_to_gguf.py --mmproj of qwen3_5-vl-tiny): transformers\' embeddings', function () {
    [$d, $ref, $g] = vl_tiny();
    $vis = new QwenVision("$d/mmproj.gguf", ['image_token_id' => 120, 'vision_start_token_id' => 122, 'vision_end_token_id' => 123], DType::Float32, project: P());
    check($vis->config['depth'] === 2 && $vis->config['patch_size'] === 4 && $vis->config['num_position_embeddings'] === 16, 'the configuration from the metadata: ' . json_encode($vis->config));
    close(flat($vis->encode($ref->get('pixel_values'), $g('grid_thw'))), $g('vision_embeds'), 1e-4, 'the embeddings');
    try { new QwenVision("$d/mmproj.gguf"); check(false, 'no error'); }
    catch (InvalidArgumentException $e) { check(str_contains($e->getMessage(), 'tokenizer'), $e->getMessage()); }
});
