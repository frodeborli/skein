<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* models from the public GGUF mirrors (SKEIN_GGUF_MODELS: a directory with the files the tests name; each test skips without its file) */

t("gguf: Gemma 3's local layers attend over their sliding window: beyond 512 positions the logits follow llama.cpp's (CPU, SKEIN_LLAMA_GREEDY), without the window they do not", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/google_gemma-3-1b-it-Q8_0.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with google_gemma-3-1b-it-Q8_0.gguf, and SKEIN_LLAMA_GREEDY)\n"; return; }
    $doc = implode("\n", array_map(fn($i) => "Item $i: the " . ['red', 'green', 'blue', 'grey'][$i % 4] . " box on shelf " . ($i * 7 % 13) . " holds " . ($i * 37 % 101) . " screws.", range(1, 50)));
    $prompt = "<bos><start_of_turn>user\n$doc\n\nList every box on shelf 3 with its colour and its number of screws.<end_of_turn>\n<start_of_turn>model\n";
    $n = 16;
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg($prompt) . ' 2>/dev/null'), true);
    $np = count($o['prompt']);
    check($np > 600, "a prompt of $np tokens");
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }   /* (the reference backend takes minutes for 650 positions) */
    $model = Skein\models\load($f, Buffers\DType::Float32, project: P());
    $run = function (Skein\models\CausalLM $model) use ($o, $np, $n, $opts) {   /* teacher-forced along llama.cpp's tokens: per step, our logit of its best token minus its top logit, and our best */
        $gen = new Skein\models\Generator($model, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = [$l[$o['ids'][$k][0]] - $o['ids'][$k][2], array_search(max($l), $l)];
        }
        return $r;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $with = $run($model);
    $mean = array_sum(array_map('abs', array_column($with, 0))) / $n;
    check($mean < 0.02 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    foreach ($with as $k => [, $best]) check($best === $o['ids'][$k][0] || $o['ids'][$k][3] < 0.02 * abs($o['ids'][$k][2]), "step $k: $best, llama.cpp {$o['ids'][$k][0]} by {$o['ids'][$k][3]}");
    $without = $run(new Skein\models\Gemma3($model->weights, ['sliding_window' => 0] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: P()));
    $mean0 = array_sum(array_map('abs', array_column($without, 0))) / $n;
    check($mean0 > 5 * $mean, sprintf('without the window the logits differ by %.3f on average, with it by %.3f', $mean0, $mean));
});
