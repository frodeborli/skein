<?php
use Buffers\DType;
use function Skein\models\{load};

/** tokens through the step graph one at a time; returns the logits of the last one and the greedy token after each */
function run_tiny(string $dir, string $backend): array
{
    $exp = json_decode(file_get_contents("$dir/expected.json"), true);
    $m = load($dir);
    $g = new Skein\models\Generator($m, 16, ['backend' => $backend]);
    $greedy = [];
    foreach ($exp['tokens'] as $i => $t) {
        if ($i === count($exp['tokens']) - 1) {
            $g->step($t, true);
        } else {
            $greedy[] = $g->step($t);
        }
    }
    return [flat($g->logits()), $greedy, $exp];
}

foreach (['reference', 'onnxruntime'] as $backend) {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        t("models: $name through the step graph matches transformers (logits within 2e-4, every greedy token) on $backend", function () use ($name, $backend) {
            if ($backend === 'onnxruntime' && !isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
            [$logits, $greedy, $exp] = run_tiny(__DIR__ . "/data/$name", $backend);
            close($logits, $exp['last_logits'], 2e-4, "$name last logits");
            check($greedy === array_slice($exp['argmax'], 0, count($greedy)), "$name greedy: " . json_encode($greedy) . ' want ' . json_encode(array_slice($exp['argmax'], 0, count($greedy))));
        });
    }
}

t('models: load() dispatches on model_type; unknown types are an error', function () {
    check(load(__DIR__ . '/data/llama-tiny') instanceof Skein\models\Llama);
    check(load(__DIR__ . '/data/qwen3_5-tiny') instanceof Skein\models\Qwen3_5);
    $d = sys_get_temp_dir() . '/bm' . getmypid(); mkdir($d);
    copy(__DIR__ . '/data/llama-tiny/model.safetensors', "$d/model.safetensors");
    file_put_contents("$d/config.json", json_encode(['model_type' => 'mamba']));
    try { load($d); throw new RuntimeException('no error'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'mamba'), $e->getMessage()); }
    array_map('unlink', glob("$d/*")); rmdir($d);
});

t('generator: sampling stays deterministic with a seed; top-k 1 is greedy; stop tokens end the stream', function () {
    $m = load(__DIR__ . '/data/qwen3_5-tiny');
    $g = new Skein\models\Generator($m, 32, ['backend' => isset(Skein\backends()['onnxruntime']) ? 'onnxruntime' : 'reference']);
    $greedy = iterator_to_array($g->generate([5, 17, 3], 6), false);
    $g->reset();
    check(iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 0.7, 'top_k' => 1, 'seed' => 3]), false) === $greedy, 'top_k 1 must be greedy');
    $g->reset();
    $a = iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 11]), false);
    $g->reset();
    $b = iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 11]), false);
    check($a === $b, 'the same seed must give the same tokens');
    $g->reset();
    check(iterator_to_array($g->generate([5, 17, 3], 6, ['stop' => [$greedy[2]]]), false) === array_slice($greedy, 0, 3), 'stop token');
});

foreach (['reference', 'onnxruntime'] as $backend) {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        t("models: $name prefilled in chunks (4 at a time, 3 left over) gives the same logits as token by token, on $backend", function () use ($name, $backend) {
            if ($backend === 'onnxruntime' && !isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
            $dir = __DIR__ . "/data/$name";
            $exp = json_decode(file_get_contents("$dir/expected.json"), true);
            $g = new Skein\models\Generator(load($dir), 16, ['backend' => $backend, 'prefillChunk' => 4]);
            $g->feed(array_slice($exp['tokens'], 0, -1));
            check($g->position === 10, 'position ' . $g->position);
            $g->step(end($exp['tokens']), true);
            close(flat($g->logits()), $exp['last_logits'], 2e-4, "$name chunked prefill");
        });
    }
}

t('generator: sampleK (top-k chosen in the graph) is greedy at temperature 0 and deterministic with a seed', function () {
    $m = load(__DIR__ . '/data/qwen3_5-tiny');
    $backend = isset(Skein\backends()['onnxruntime']) ? 'onnxruntime' : 'reference';
    $plain = new Skein\models\Generator($m, 32, ['backend' => $backend]);
    $greedy = iterator_to_array($plain->generate([5, 17, 3], 6), false);
    $g = new Skein\models\Generator($m, 32, ['backend' => $backend, 'sampleK' => 16]);
    check(iterator_to_array($g->generate([5, 17, 3], 6), false) === $greedy, 'greedy through the top-k outputs');
    [$v, $i] = $g->candidates();
    check(count($v) === 16 && count($i) === 16 && $v[0] >= $v[15], 'the candidates are the 16 highest, best first');
    $g->reset();
    $a = iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 1.2, 'top_p' => 0.9, 'seed' => 4]), false);
    $g->reset();
    $b = iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 1.2, 'top_p' => 0.9, 'seed' => 4]), false);
    check($a === $b, 'same seed, same tokens');
    $g->reset();
    check(iterator_to_array($g->generate([5, 17, 3], 6, ['temperature' => 0.8, 'top_k' => 1, 'seed' => 9]), false) === $greedy, 'top_k 1 is greedy');
});

t('generator: speculative decoding with the model\'s MTP head (mtp => k) gives exactly the greedy tokens, for k = 1..3 (QWEN35_DIR: a Qwen3.5 checkpoint with mtp.*)', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/config.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    if (!isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
    ini_set('memory_limit', '-1');   // a real checkpoint: its converted embedding table alone is 1 GB
    $m = load($d, DType::Float32);
    if (!$m instanceof Skein\models\Qwen3_5 || !$m->hasMtp()) { echo "     (skipped: no MTP head)\n"; return; }
    $prompt = Skein\tokenizers\load($d)->encode("<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n");
    $opts = ['backend' => 'onnxruntime'];
    $want = iterator_to_array((new Skein\models\Generator($m, 128, $opts))->generate($prompt, 24), false);
    foreach ([1, 2, 3] as $k) {
        $g = new Skein\models\Generator($m, 128, $opts + ['mtp' => $k]);
        $got = iterator_to_array($g->generate($prompt, 24), false);
        check($got === $want, "k=$k: " . json_encode($got) . ' want ' . json_encode($want));
        check($g->rounds > 0 && $g->accepted <= $g->rounds * $k, "k=$k: rounds and accepted drafts are counted");
    }
});
