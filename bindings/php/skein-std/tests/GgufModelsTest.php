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

t("gguf: Gemma 2's soft-capped attention scores and final logits (architecture gemma2: no query/key norms, a window on every other layer) follow llama.cpp's (CPU, SKEIN_LLAMA_GREEDY); with another cap they do not", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/gemma2-2b.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with gemma2-2b.gguf (ollama's gemma2:2b), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 16;
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("<bos>The history of the Hanseatic League begins in the twelfth century, when merchants from") . ' 2>/dev/null'), true);
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project(matmulPrecision: 'highest'));
    check($model instanceof Skein\models\Gemma3 && $model->config['attn_logit_softcapping'] == 50.0 && $model->config['final_logit_softcapping'] == 30.0, 'the builder is Gemma3 with the caps of the file');
    check($model->cacheDtype === Buffers\DType::Float16 && str_contains((string)$model->cacheNote, 'caches in Float16: its keys and values are at most'), 'gemma-2b: Float16 caches proven by kvBound: ' . $model->cacheDtype->name . ' ' . $model->cacheNote);
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $run = function (Skein\models\CausalLM $m) use ($o, $np, $n, $opts) {
        $gen = new Skein\models\Generator($m, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = $l[$o['ids'][$k][0]] - $o['ids'][$k][2];
        }
        return array_sum(array_map('abs', $r)) / $n;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $mean = $run($model);
    gc_collect_cycles();
    check($mean < 0.02 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    foreach (['attn_logit_softcapping' => 1.0, 'final_logit_softcapping' => 0.0] as $key => $other) {   // (the file's attention cap 50 hardly bites on a short prompt: a cap of 1 does)
        $m = new Skein\models\Gemma3($model->weights, [$key => $other] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: new Skein\Project(matmulPrecision: 'highest'));
        $m->cacheLayout = $model->cacheLayout;
        $mean0 = $run($m);
        gc_collect_cycles();
        check($mean0 > 3 * $mean, sprintf('with %s %s the logits differ by %.3f on average, with the file\'s %.3f', $key, $other, $mean0, $mean));
    }
});

t("gguf: Gemma 1 (archs round 14; architecture gemma: Gemma 2's layers with one norm before the attention and one before the MLP, no windows, no soft-capping, multi-query attention) follows llama.cpp's logits (CPU, SKEIN_LLAMA_GREEDY); with the norms' offset applied twice it does not", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/gemma-2b.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with gemma-2b.gguf (ollama's gemma:2b), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 16;
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("<bos>The history of the Hanseatic League begins in the twelfth century, when merchants from") . ' 2>/dev/null'), true);
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project(matmulPrecision: 'highest'));
    check($model instanceof Skein\models\Gemma3 && $model->config['model_type'] === 'gemma' && !isset($model->config['attn_logit_softcapping']), 'the builder is Gemma3 as architecture gemma, without caps');
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $run = function (Skein\models\CausalLM $m) use ($o, $np, $n, $opts) {
        $gen = new Skein\models\Generator($m, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = $l[$o['ids'][$k][0]] - $o['ids'][$k][2];
        }
        return array_sum(array_map('abs', $r)) / $n;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $mean = $run($model);
    gc_collect_cycles();
    check($mean < 0.02 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    $m = new Skein\models\Gemma3($model->weights, ['norm_offset' => true] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: new Skein\Project(matmulPrecision: 'highest'));
    $m->cacheLayout = $model->cacheLayout;
    $mean0 = $run($m);
    gc_collect_cycles();
    check($mean0 > 3 * $mean, sprintf('with the norms\' offset applied again the logits differ by %.3f on average, with the file\'s %.3f', $mean0, $mean));
});


t("gguf: LFM3 1.7B (architecture lfm3: short-convolution layers and gated sliding-window / global attention layers, sandwich norms) follows llama.cpp's logits (CPU, SKEIN_LLAMA_GREEDY, a llama.cpp with lfm3); with another rotary base on the sliding layers it does not", function () {
    ini_set('memory_limit', '-1');
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/lfm3-1.7b.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with lfm3-1.7b.gguf (ollama's lfm3:1.7b-q4_K_M), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 12;
    $o = json_decode((string)shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("The history of the Hanseatic League begins in the twelfth century, when merchants from") . ' 2>/dev/null'), true);
    if (!is_array($o) || !isset($o['ids'])) { echo "     (skipped: SKEIN_LLAMA_GREEDY has no lfm3)\n"; return; }
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project(matmulPrecision: 'highest'));
    check($model instanceof Skein\models\Lfm3 && $model->config['conv_L_cache'] == 7, 'the builder is Lfm3 with the file\'s convolution length');
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $run = function (Skein\models\CausalLM $m) use ($o, $np, $n, $opts) {
        $gen = new Skein\models\Generator($m, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = $l[$o['ids'][$k][0]] - $o['ids'][$k][2];
        }
        return array_sum(array_map('abs', $r)) / $n;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $mean = $run($model);
    gc_collect_cycles();
    check($mean < 0.02 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    $m = new Skein\models\Lfm3($model->weights, ['rope_local_base_freq' => 1000000.0] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: new Skein\Project(matmulPrecision: 'highest'));
    $m->cacheLayout = $model->cacheLayout;
    $mean0 = $run($m);
    check($mean0 > 3 * $mean, sprintf('with the sliding layers at the global base the logits differ by %.3f on average, with the file\'s %.3f', $mean0, $mean));
});

t("gguf: Nemotron-H 4B (architecture nemotron_h: Mamba2, attention and feed-forward blocks) follows llama.cpp's logits (CPU, SKEIN_LLAMA_GREEDY, a llama.cpp with nemotron_h); with another norm epsilon it does not", function () {
    ini_set('memory_limit', '-1');
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/nemotron3-nano-4b.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with nemotron3-nano-4b.gguf (ollama's nemotron-3-nano:4b), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 12;
    $o = json_decode((string)shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("The history of the Hanseatic League begins in the twelfth century, when merchants from") . ' 2>/dev/null'), true);
    if (!is_array($o) || !isset($o['ids'])) { echo "     (skipped: SKEIN_LLAMA_GREEDY has no nemotron_h)\n"; return; }
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project(matmulPrecision: 'highest'));
    check($model instanceof Skein\models\NemotronH && $model->config['ssm_heads'] == 96, 'the builder is NemotronH with the file\'s Mamba2 heads');
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $run = function (Skein\models\CausalLM $m) use ($o, $np, $n, $opts) {
        $gen = new Skein\models\Generator($m, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = $l[$o['ids'][$k][0]] - $o['ids'][$k][2];
        }
        return array_sum(array_map('abs', $r)) / $n;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $mean = $run($model);
    gc_collect_cycles();
    check($mean < 0.02 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    $m = new Skein\models\NemotronH($model->weights, ['rms_norm_eps' => 0.1] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: new Skein\Project(matmulPrecision: 'highest'));
    $m->cacheLayout = $model->cacheLayout;
    $mean0 = $run($m);
    check($mean0 > 3 * $mean, sprintf('with a norm epsilon of 0.1 the logits differ by %.3f on average, with the file\'s %.3f', $mean0, $mean));
});

t("gguf: Gemma 4 E2B (architecture gemma4: per-layer head dimensions, the last 20 layers sharing the keys and values of earlier ones, per-layer embeddings, the gemma4 tokenizer) follows llama.cpp's tokens and logits (CPU, SKEIN_LLAMA_GREEDY); without the shared keys and values it does not", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/gemma4-e2b.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with gemma4-e2b.gguf (ollama's gemma4:e2b), and SKEIN_LLAMA_GREEDY)\n"; return; }
    ini_set('memory_limit', '-1');
    $n = 16;
    $text = "The history of the Hanseatic League begins in the twelfth century, when merchants from Norwegian: Blåbærsyltetøy på brød,\n\n日本語 🎉";
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg($text) . ' 2>/dev/null'), true);
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project(matmulPrecision: 'highest'));
    check($model instanceof Skein\models\Gemma4, 'the builder is Gemma4');
    $tok = Skein\tokenizers\Tokenizer::fromGguf($model->weights->file->metadata);
    check($tok->encode($text) === $o['prompt'], 'the prompt tokens differ from llama.cpp\'s: ' . json_encode($tok->encode($text)) . ' against ' . json_encode($o['prompt']));
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $run = function (Skein\models\CausalLM $m) use ($o, $np, $n, $opts) {
        $gen = new Skein\models\Generator($m, $np + $n + 8, $opts);
        $gen->feed(array_slice($o['prompt'], 0, -1));
        $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[$np - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = $l[$o['ids'][$k][0]] - $o['ids'][$k][2];
        }
        return array_sum(array_map('abs', $r)) / $n;
    };
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $mean = $run($model);
    gc_collect_cycles();
    check($mean < 0.07 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    $m = new Skein\models\Gemma4($model->weights, ['num_kv_shared_layers' => 0] + $model->config, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: new Skein\Project(matmulPrecision: 'highest'));
    $m->cacheLayout = $model->cacheLayout;
    $mean0 = $run($m);
    check($mean0 > 3 * $mean, sprintf('with every layer keeping its own keys and values the logits differ by %.3f on average, with the shared ones by %.3f', $mean0, $mean));
});

t("round 100: Gemma 3 12B's global layers scale their rotary positions linearly (the file's rope.scaling linear 8; ignored, the greedy tokens left llama.cpp's where its two best logits were 0.3 to 0.8 apart): teacher-forced along llama.cpp's greedy tokens (CPU, SKEIN_LLAMA_GREEDY) the logits follow its; without the scaling they differ more", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/gemma-3-12b-it-Q4_K_M.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with gemma-3-12b-it-Q4_K_M.gguf (ggml-org/gemma-3-12b-it-GGUF), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 24;
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("<bos>The history of the Hanseatic League begins in the twelfth century, when merchants from Lübeck") . ' 2>/dev/null'), true);
    $np = count($o['prompt']);
    $opts = ['backend' => 'reference'];
    /* (round 104) the plugin's Q4_K product with its sums in a fixed order: the same bits every run. The bound (without the scaling, twice as far
     * from llama.cpp) failed once by 0.003 (0.407 against 2 x 0.205) under the default atomic sums, whose order changes the logits from run to run */
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d, 'q4k_mma_sums' => 'ordered']; break; }
    $pp = new Skein\Project();   // (prefer 'speed': llama.cpp's numerics, the weights as blocks; under the tests' 'accuracy' the 12B's weights are dense Float32, 45 GB)
    $model = Skein\models\load($f, Buffers\DType::Float32, project: $pp);
    check(($model->config['rope_scaling'] ?? null) == ['rope_type' => 'linear', 'factor' => 8.0], 'rope_scaling ' . json_encode($model->config['rope_scaling'] ?? null));
    $run = function (Skein\models\CausalLM $model) use ($o, $np, $n, $opts) {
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
    gc_collect_cycles();
    $mean = array_sum(array_map('abs', array_column($with, 0))) / $n;
    check($mean < 0.01 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    foreach ($with as $k => [, $best]) check($best === $o['ids'][$k][0] || $o['ids'][$k][3] < 0.01 * abs($o['ids'][$k][2]), "step $k: $best, llama.cpp {$o['ids'][$k][0]} by {$o['ids'][$k][3]}");
    $cfg = $model->config; unset($cfg['rope_scaling']);
    $m0 = new Skein\models\Gemma3($model->weights, $cfg, Buffers\DType::Float32, cacheDtype: $model->cacheDtype, project: $pp, numerics: 'auto');
    $m0->cacheLayout = $model->cacheLayout;
    $without = $run($m0);
    $mean0 = array_sum(array_map('abs', array_column($without, 0))) / $n;
    /* (ternary round 2) 1.5 times, not 2: on ggml 1.0 (llama.cpp 29b52d3) Skein with the scaling is 0.176 from that llama.cpp's CPU logits on
     * these 24 steps and 0.281 without it (0.204 / 0.376 from the previous pin's llama.cpp); the two llama.cpp versions' own CPU runs are 0.224
     * apart on average (runs/ternary/r2/gemma-oracle-*.json). The oracle's noise is of the size of the margin the factor 2 asked for */
    check($mean0 > 1.5 * $mean, sprintf('without the scaling the logits differ by %.3f on average, with it by %.3f', $mean0, $mean));
});

t("gguf: Qwen3.6-35B-A3B (architecture qwen35moe: Qwen3.5's layers, routed experts and a shared expert for the MLP) gives llama.cpp's greedy tokens (CPU, SKEIN_LLAMA_GREEDY), teacher-forced over 16 tokens; the file's multi-token-prediction block is not counted as a layer", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf, and SKEIN_LLAMA_GREEDY)\n"; return; }
    $opts = null;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (str_starts_with($d, 'ggml-cuda')) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    if ($opts === null) { echo "     (skipped: no ggml-cuda device; the model is 21 GB)\n"; return; }
    ini_set('memory_limit', '-1');
    $n = 16;
    $prompt = 'The history of the Hanseatic League begins in the twelfth century, when merchants from';
    $o = json_decode(shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg($prompt) . ' 2>/dev/null'), true);
    check(is_array($o), 'llama-greedy gave no result');
    $np = count($o['prompt']);
    $model = Skein\models\load($f, Buffers\DType::Float32);   /* (not the tests' project: preferring accuracy the 22 GB file takes 25 GB, more than a 24 GB card) */
    check($model instanceof Skein\models\Qwen3_5 && $model->config['num_experts'] === 256 && $model->config['num_hidden_layers'] === 40, 'the builder is Qwen3_5 with the experts of the configuration');
    $gen = new Skein\models\Generator($model, $np + $n + 8, $opts);
    $gen->feed(array_slice($o['prompt'], 0, -1));
    $seq = array_merge($o['prompt'], array_column($o['ids'], 0));
    $same = 0;
    for ($k = 0; $k < $n; $k++) {   /* per step our greedy token against llama.cpp's (the logits themselves would need the dense head next to a 22 GB file: more than a 24 GB card) */
        $best = $gen->step($seq[$np - 1 + $k]);
        $same += $best === $o['ids'][$k][0];
        check($best === $o['ids'][$k][0] || ($best === $o['ids'][$k][1] && $o['ids'][$k][3] < 0.02 * abs($o['ids'][$k][2])), "step $k: $best, llama.cpp {$o['ids'][$k][0]} then {$o['ids'][$k][1]} by {$o['ids'][$k][3]}");
    }
    check($same >= $n - 2, "$same of $n greedy tokens are llama.cpp's");
});

t("ternary round 1: bonsai-2 2B (Prism ML, Ollama's bonsai-2:2b: Q2_0 ternary weights folded with Hadamard rotations, prism.hadamard version 2 with the head tied to the rotated token embedding): teacher-forced along llama.cpp's greedy tokens (CPU, SKEIN_LLAMA_GREEDY of a llama.cpp with Q2_0, ggml 1.0 or later) the logits follow its", function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/Ternary-Bonsai-2-2B-Q2_0.gguf';
    if (!is_file($f) || !getenv('SKEIN_LLAMA_GREEDY')) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with Ternary-Bonsai-2-2B-Q2_0.gguf (ollama bonsai-2:2b), and SKEIN_LLAMA_GREEDY)\n"; return; }
    $n = 16;
    $o = json_decode((string)shell_exec('CUDA_VISIBLE_DEVICES= ' . escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . " " . escapeshellarg($f) . " $n " . escapeshellarg("The history of the Hanseatic League begins in the twelfth century, when merchants from Lübeck") . ' 2>/dev/null'), true);
    if (!$o) { echo "     (skipped: SKEIN_LLAMA_GREEDY does not read the file: a llama.cpp without Q2_0 or prism.hadamard)\n"; return; }
    $np = count($o['prompt']);
    $opts = ['backend' => 'reference'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $opts = ['backend' => 'ggml', 'device' => $d]; break; }
    $model = Skein\models\load($f, Buffers\DType::Float32, project: new Skein\Project());   // (prefer 'speed': llama.cpp's numerics, the weights as blocks)
    check($model->weights->rotation('model.layers.0.mlp.down_proj.weight') !== null && $model->weights->rotation('model.embed_tokens.weight', true) !== null, 'the folded weights and the rotated embedding are read');
    $run = function (Skein\models\CausalLM $model) use ($o, $np, $n, $opts) {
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
});
