<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\models\{load};

/** a model for $backend in the tests' project: on ggml at matmul precision 'high' (ggml-cuda's and ggml-vulkan's Float32 products; the tests' prefer 'accuracy' asks for 'highest'); $slots and $settings: load()'s */
function mload(string $dir, string $backend, DType $dt = DType::Float32, int|string|null $slots = null, array $settings = []): Skein\models\CausalLM
{
    return load($dir, $dt, project: P(), slots: $slots, settings: ($backend === 'ggml' ? ['matmulPrecision' => 'high'] : []) + $settings);
}

/** tokens through the step graph one at a time; returns the logits of the last one and the greedy token after each */
function run_tiny(string $dir, string $backend): array
{
    $exp = json_decode(file_get_contents("$dir/expected.json"), true);
    $m = mload($dir, $backend);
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

foreach (['reference', 'ggml'] as $backend) {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        t("models: $name through the step graph matches transformers (logits within 2e-4, every greedy token) on $backend", function () use ($name, $backend) {
            if ($backend === 'ggml' && !isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
            [$logits, $greedy, $exp] = run_tiny(__DIR__ . "/data/$name", $backend);
            close($logits, $exp['last_logits'], $backend === 'ggml' ? 2e-3 : 2e-4, "$name last logits");
            check($greedy === array_slice($exp['argmax'], 0, count($greedy)), "$name greedy: " . json_encode($greedy) . ' want ' . json_encode(array_slice($exp['argmax'], 0, count($greedy))));
        });
    }
}

foreach (array_unique(array_map(fn($d) => explode(':', $d)[0] . ':0', array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')))) as $dev) {
    t("models (regression): qwen3_5-tiny's slot decoder on $dev gives the reference backend's logits within 1e-4 at every step (Float32 products): the gated delta rule's q and k normalised as defined, x * rsqrt(sum(x^2) + 1e-6), not as ggml's x / max(|x|, eps) (7.6e-4 apart on this model's small keys)", function () use ($dev) {
        $dir = __DIR__ . '/data/qwen3_5-tiny';
        $exp = json_decode(file_get_contents("$dir/expected.json"), true);
        $g = new Skein\models\Generator(mload($dir, 'ggml'), 16, ['backend' => 'ggml', 'device' => $dev]);
        $r = new Skein\models\Generator(mload($dir, 'reference'), 16, ['backend' => 'reference']);
        $worst = 0.0;
        foreach ($exp['tokens'] as $t) {
            $g->step($t, true); $r->step($t, true);
            foreach (array_map(null, flat($g->logits()), flat($r->logits())) as [$a, $b]) $worst = max($worst, abs($a - $b));
        }
        check($worst <= 1e-4, sprintf('largest difference %.2e', $worst));
    });
}

t('models: load($dir, Float16) holds the weights in Float16 and computes in Float32 (round 83): greedy tokens as the Float32 model, logits within the weights\' rounding; a model being trained computes in its dtype', function () {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        $exp = json_decode(file_get_contents("$dir/expected.json"), true);
        $m = load($dir, DType::Float16, project: P());
        check($m->dtype === DType::Float32 && $m->weightDtype === DType::Float16 && $m->cacheDtype === DType::Float16, "$name: compute {$m->dtype->name}, weights {$m->weightDtype->name}, caches {$m->cacheDtype->name}");
        $g = new Skein\models\Generator($m, 16, ['backend' => 'reference']);
        $greedy = [];
        foreach ($exp['tokens'] as $i => $t) {
            if ($i === count($exp['tokens']) - 1) $g->step($t, true); else $greedy[] = $g->step($t);
        }
        close(flat($g->logits()), $exp['last_logits'], 2e-2, "$name last logits (Float16 weights)");
        check($greedy === array_slice($exp['argmax'], 0, count($greedy)), "$name greedy: " . json_encode($greedy));
    }
    check(load(__DIR__ . '/data/llama-tiny', DType::Float16, weights: new Skein\train\Parameters(__DIR__ . '/data/llama-tiny'))->dtype === DType::Float16, 'a trained model computes in its dtype');
});

t('models: load() dispatches on model_type; unknown types are an error', function () {
    check(load(__DIR__ . '/data/llama-tiny') instanceof Skein\models\Llama);
    check(load(__DIR__ . '/data/qwen3_5-tiny') instanceof Skein\models\Qwen3_5);
    $d = sys_get_temp_dir() . '/bm' . getmypid(); mkdir($d);
    copy(__DIR__ . '/data/llama-tiny/model.safetensors', "$d/model.safetensors");
    file_put_contents("$d/config.json", json_encode(['model_type' => 'mamba']));
    try { load($d); throw new RuntimeException('no error'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'mamba'), $e->getMessage()); }
    array_map('unlink', glob("$d/*")); rmdir($d);
});

t('models (compiler 4): tie_word_embeddings as transformers reads it: tied, the head is the embedding and a file\'s lm_head.weight is not read (Qwen3-0.6B\'s file carries one: Skein trained it as a second table, 751.6M parameters where transformers trains 596M); untied, the file\'s lm_head.weight, and none in the file an error; the key absent, the default of the model_type\'s configuration class (llama: untied, smollm3: tied)', function () {
    $src = __DIR__ . '/data/llama-tiny';
    $w = Skein\safetensors\load("$src/model.safetensors")->outputs;
    $emb = $w['model.embed_tokens.weight'];
    $head = (new Skein\Cast(new Skein\Mul(new Skein\Cast($emb, DType::Float32), -0.5), $emb->dtype))->compute();   // (another table: logits of another sign)
    $base = json_decode(file_get_contents("$src/config.json"), true);
    $dirs = [];
    $make = function (?bool $tie, string $type, bool $withHead) use (&$dirs, $w, $head, $base): string {
        $d = sys_get_temp_dir() . '/tie' . getmypid() . '-' . count($dirs); @mkdir($d); $dirs[] = $d;
        Skein\safetensors\save($withHead ? $w + ['lm_head.weight' => $head] : $w, "$d/model.safetensors");
        $c = ['model_type' => $type] + $base; unset($c['tie_word_embeddings']);
        if ($tie !== null) $c['tie_word_embeddings'] = $tie;
        file_put_contents("$d/config.json", json_encode($c));
        return $d;
    };
    $logits = function (string $d): array {
        $g = new Skein\models\Generator(load($d), 16, ['backend' => 'reference']);
        $g->step(5, true);
        return flat($g->logits());
    };
    $want = $logits($src);   // (the file has no lm_head: the embedding)
    close($logits($make(true, 'llama', true)), $want, 1e-6, 'tied, a file with lm_head.weight: the embedding\'s logits');
    check(array_keys(array_filter(load($make(true, 'llama', true))->trainable()->parameters(), fn($k) => str_contains($k, 'lm_head'), ARRAY_FILTER_USE_KEY)) === [], 'tied: no lm_head among the trained parameters');
    $td = $make(true, 'llama', true); $gf = "$td/tied.gguf";
    Skein\gguf\export(new Skein\safetensors\Weights($td), $td, $gf, 'f32');
    check(!isset((new Skein\gguf\GgufFile($gf))->tensors['output.weight']), 'tied: gguf\\export() writes no output.weight (llama.cpp\'s tied layout: token_embd is the head)'); @unlink($gf);
    $untied = $logits($make(false, 'llama', true));
    check(abs($untied[0] - $want[0]) > 1e-3, 'untied: the file\'s lm_head.weight');
    close($logits($make(null, 'llama', true)), $untied, 1e-6, 'llama without the key: untied');
    close($logits($make(null, 'smollm3', true)), $want, 1e-6, 'smollm3 without the key: tied');
    try { $logits($make(false, 'llama', false)); check(false, 'untied without lm_head.weight: no error'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'lm_head.weight'), $e->getMessage()); }
    foreach ($dirs as $d) { array_map('unlink', glob("$d/*")); rmdir($d); }
});

t('generator: sampling stays deterministic with a seed; top-k 1 is greedy; stop tokens end the stream', function () {
    $backend = isset(Skein\backends()['ggml']) ? 'ggml' : 'reference';
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', $backend);
    $g = new Skein\models\Generator($m, 32, ['backend' => $backend]);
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

foreach (['reference', 'ggml'] as $backend) {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        t("models: $name prefilled in chunks (4 at a time, 3 left over) gives the same logits as token by token, on $backend", function () use ($name, $backend) {
            if ($backend === 'ggml' && !isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
            $dir = __DIR__ . "/data/$name";
            $exp = json_decode(file_get_contents("$dir/expected.json"), true);
            $g = new Skein\models\Generator(mload($dir, $backend), 16, ['backend' => $backend, 'prefillChunk' => 4]);
            $g->feed(array_slice($exp['tokens'], 0, -1));
            check($g->position === 10, 'position ' . $g->position);
            $g->step(end($exp['tokens']), true);
            close(flat($g->logits()), $exp['last_logits'], $backend === 'ggml' ? 2e-3 : 2e-4, "$name chunked prefill");
        });
    }
}

t('generator: sampleK (top-k chosen in the graph) is greedy at temperature 0 and deterministic with a seed', function () {
    $backend = isset(Skein\backends()['ggml']) ? 'ggml' : 'reference';
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', $backend);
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

/**
 * Greedy decoding with the gap between the two highest logits at every step (sampleK 2: the graph picks them): the reference for comparisons that
 * allow a different token only where the model itself could not tell the two apart.
 * @return array{list<int>, list<float>, list<float>} tokens, gaps, the highest logit
 */
function greedy_with_gaps(Skein\models\CausalLM $m, array $prompt, int $n, array $opts): array
{
    $g = new Skein\models\Generator($m, 128, $opts + ['sampleK' => 2]);
    $last = array_pop($prompt);
    $g->feed($prompt);
    $tokens = $gaps = $tops = [];
    for ($i = 0, $t = $last; $i < $n; $i++) {
        $t = $g->step($t);
        [$v] = $g->candidates();
        $tokens[] = $t;
        $gaps[] = $v[0] - $v[1];
        $tops[] = $v[0];
    }
    return [$tokens, $gaps, $tops];
}

t('generator: speculative decoding with the model\'s MTP head (mtp => k) gives the greedy tokens, for k = 1..3, except where the two best logits are a near-tie (QWEN35_DIR: a Qwen3.5 checkpoint with mtp.*)', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/config.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    ini_set('memory_limit', '-1');   // a real checkpoint: its converted embedding table alone is 1 GB
    $m = mload($d, 'ggml', DType::Float32);
    if (!$m instanceof Skein\models\Qwen3_5 || !$m->hasMtp()) { echo "     (skipped: no MTP head)\n"; return; }
    $prompt = Skein\tokenizers\load($d)->encode("<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n");
    $opts = ['backend' => 'ggml'];
    [$want, $gaps, $tops] = greedy_with_gaps($m, $prompt, 24, $opts);
    check($want === iterator_to_array((new Skein\models\Generator($m, 128, $opts))->generate($prompt, 24), false), 'greedy_with_gaps() is greedy decoding');
    foreach ([1, 2, 3] as $k) {
        $g = new Skein\models\Generator($m, 128, $opts + ['mtp' => $k]);
        $got = iterator_to_array($g->generate($prompt, 24), false);
        $why = Skein\models\internal\greedy_agrees($got, $want, $gaps, $tops, DType::Float32);
        check($why === null, "k=$k: $why: " . json_encode($got) . ' want ' . json_encode($want));
        check($g->rounds > 0 && $g->accepted <= $g->rounds * $k, "k=$k: rounds and accepted drafts are counted");
    }
    // the comparison itself: a different token where the logits are far apart is a divergence, one at a near-tie is not
    $far = $want; $far[3] = $far[3] + 1; $gapsFar = $gaps; $gapsFar[3] = 1.0;
    check(Skein\models\internal\greedy_agrees($far, $want, $gapsFar, $tops, DType::Float32) !== null, 'a real divergence is reported');
    $gapsTie = $gaps; $gapsTie[3] = 0.0;
    check(Skein\models\internal\greedy_agrees($far, $want, $gapsTie, $tops, DType::Float32) === null, 'a near-tie is not');
});

t('generator: the MTP layer\'s weights read as 4-bit blocks (the option mtpDraft, round 98; numerics mixed) change how many drafts are accepted, never a token: the tokens of mtpDraft dense, and the weights block-quantised (QWEN35_DIR)', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/config.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    ini_set('memory_limit', '-1');
    $prompt = Skein\tokenizers\load($d)->encode("<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n");
    $tokens = [];
    foreach (['dense', 'q4_k', 'q8_0'] as $draft) {   /* (a model each: asBlocks() changes how its Weights read the tensors) */
        $m = load($d, DType::Float32, 'mixed', project: P(), settings: ['matmulPrecision' => 'high']);
        if (!$m instanceof Skein\models\Qwen3_5 || !$m->hasMtp()) { echo "     (skipped: no MTP head)\n"; return; }
        $g = new Skein\models\Generator($m, 128, ['backend' => 'ggml', 'mtp' => 2, 'mtpDraft' => $draft]);
        $tokens[$draft] = iterator_to_array($g->generate($prompt, 24), false);
        check($m->weights->quantFormat('mtp.fc.weight') === ($draft === 'dense' ? null : $draft), "mtpDraft $draft: mtp.fc.weight is read as " . json_encode($m->weights->quantFormat('mtp.fc.weight')));
        check($g->rounds > 0 && $g->accepted > 0, "mtpDraft $draft: {$g->accepted} drafts accepted in {$g->rounds} rounds");
    }
    check($tokens['q4_k'] === $tokens['dense'] && $tokens['q8_0'] === $tokens['dense'], 'the tokens differ: ' . json_encode($tokens));
    $refused = false;
    try { new Skein\models\Generator($m, 128, ['backend' => 'ggml', 'mtp' => 2, 'mtpDraft' => 'q3']); } catch (\ValueError) { $refused = true; }
    check($refused, 'mtpDraft q3 is refused');
});

/** fibers with the waiter set to suspend on the stream; runs until all end. @return array{array, list<int|string>} the results and the order the fibers ended */
function run_fibers(array $fns): array
{
    $prev = Skein\waiter();
    Skein\setup_async(fn($stream) => Fiber::suspend($stream));
    try {
        $fibers = $streams = $results = $order = [];
        foreach ($fns as $k => $fn) {
            $fibers[$k] = new Fiber($fn);
            $s = $fibers[$k]->start();
            if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); $order[] = $k; unset($fibers[$k]); } else $streams[$k] = $s;
        }
        while ($fibers) {
            $r = $streams; $w = $e = null;
            if (!stream_select($r, $w, $e, 30)) throw new RuntimeException('timeout');
            ksort($r);
            foreach ($r as $k => $_) {
                $s = $fibers[$k]->resume();
                if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); $order[] = $k; unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
            }
        }
        ksort($results);
        return [$results, $order];
    } finally {
        $prev === null ? Skein\reset_async() : Skein\setup_async(\Closure::fromCallable($prev));
    }
}

t('slot pools in host memory written in place (computeInto() with each pool as its own destination, as the Generator keeps them with unified memory: Apple) advance as with copies, on every ggml device (round 46: the ggml plugin handed back a new device tensor and left the host pool as it was; the gated delta states also went in in the host order; a prefill of 3 tokens wanting only the states wrote a convolution pool before the convolution read it, on Apple devices)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', 'ggml');
    $spec = $m->stateSpec(32);
    $run = function (string $backend, array $opts, bool $inPlace) use ($m, $spec) {
        $g = $m->decoder(32, true, 0, 1);
        $pb = new Skein\Project(prefer: 'accuracy', matmulPrecision: 'high', backend: $backend, options: $opts);
        $st = [];
        foreach ($spec as $n => [$dt, $shape]) { $shape[0] = 1; $st[$n] = (new Buffers\Buffer(max(1, array_product($shape)) * $dt->byteSize()))->view($dt, $shape); }
        $pos = 0; $tok = [3, 11, 11]; $seq = [];
        for ($s = 0; $s < 5; $s++) {
            $in = ['positions' => Buffers\Buffer::fromString(pack('q', $pos))->view(DType::Int64, [1]), 'slots' => Buffers\Buffer::fromString(pack('q', 0))->view(DType::Int64, [1]),
                'tokens' => Buffers\Buffer::fromString(pack('q*', ...$tok))->view(DType::Int64, [1, count($tok)])] + $st;
            if ($inPlace) {
                $into = $s ? ['next' => (new Buffers\Buffer(8))->view(DType::Int64, [1])] : [];   // (the prefill: the new states only, as the Generator's)
                foreach ($st as $k => $t) $into["out.$k"] = $t;
                $pb->computeInto($g, $into, $in);
                if (!$s) { $pos = 3; $tok = [7]; continue; }
                $next = flat($into['next'])[0];
            } else {
                $outs = $pb->compute($g, $in, 'next', ...array_map(fn($k) => "out.$k", array_keys($st)));
                if (!$s) { $i = 1; foreach ($st as $k => $_) $st[$k] = $outs[$i++]->to(Buffers\CpuDevice::get()); $pos = 3; $tok = [7]; continue; }
                $next = flat($outs[0])[0];
                $i = 1; foreach ($st as $k => $_) $st[$k] = $outs[$i++]->to(Buffers\CpuDevice::get());
            }
            $seq[] = (int)$next; $pos += count($tok); $tok = [(int)$next];
        }
        return $seq;
    };
    $want = $run('reference', [], false);
    check($run('reference', [], true) === $want, 'reference in place');
    foreach (Skein\devices() as $d) {
        if ($d['backend'] !== 'ggml') continue;
        $got = $run('ggml', ['device' => $d['name']], true);
        check($got === $want, "{$d['name']} in place: " . json_encode($got) . ' want ' . json_encode($want));
    }
});

t('round 93: the recurrent states in Float16 (CausalLM::withStateDtype(), read into Float32, advanced in Float32, stored rounded): the step graph on every ggml device in place gives the reference backend\'s tokens over the same Float16 states; the Generator holds them in Float16 wherever the model\'s numerics resolve to other than \'exact\' on the device (cleanup 8d: every device, for slot pools; one sequence without slots Float32), in Float32 under \'exact\'; the option gdn_state is gone', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', 'ggml')->withStateDtype(DType::Float16);
    $spec = $m->stateSpec(32);
    check($spec['ssm.0'][0] === DType::Float16, 'the spec: ' . $spec['ssm.0'][0]->name);
    $run = function (string $backend, array $opts) use ($m, $spec) {
        $g = $m->decoder(32, true, 0, 1);
        $pb = new Skein\Project(prefer: 'accuracy', matmulPrecision: 'high', backend: $backend, options: $opts);
        $st = [];
        foreach ($spec as $n => [$dt, $shape]) { $shape[0] = 1; $st[$n] = (new Buffers\Buffer(max(1, array_product($shape)) * $dt->byteSize()))->view($dt, $shape); }
        $pos = 0; $tok = [3, 11, 11]; $seq = [];
        for ($s = 0; $s < 6; $s++) {
            $in = ['positions' => Buffers\Buffer::fromString(pack('q', $pos))->view(DType::Int64, [1]), 'slots' => Buffers\Buffer::fromString(pack('q', 0))->view(DType::Int64, [1]),
                'tokens' => Buffers\Buffer::fromString(pack('q*', ...$tok))->view(DType::Int64, [1, count($tok)])] + $st;
            $into = $s ? ['next' => (new Buffers\Buffer(8))->view(DType::Int64, [1])] : [];
            foreach ($st as $k => $t) $into["out.$k"] = $t;
            $pb->computeInto($g, $into, $in);
            if (!$s) { $pos = 3; $tok = [7]; continue; }
            $next = flat($into['next'])[0];
            $seq[] = (int)$next; $pos += count($tok); $tok = [(int)$next];
        }
        return $seq;
    };
    $want = $run('reference', []);
    foreach (Skein\devices() as $d) {
        if ($d['backend'] !== 'ggml') continue;
        $got = $run('ggml', ['device' => $d['name']]);
        check($got === $want, "{$d['name']}: " . json_encode($got) . ' want ' . json_encode($want));
    }
    // (cleanup 8d) the Generator's choice for slot pools follows the numerics libskein resolves for the device (Skein\numerics()), on every device:
    // Float16 where they are not 'exact' (it was Float16 for slot pools on ggml-cuda only, and the option gdn_state chose); one sequence without
    // slots stays Float32
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $dt = fn($m, $dev, $o = []) => (new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $dev] + $o))->model->stateDtype()->name;
    foreach (Skein\backends()['ggml'] as $dev) {
        $num = Skein\numerics('auto', "ggml:$dev");
        $want = $num === 'exact' ? 'Float32' : 'Float16';
        check($dt(mload($dir, 'ggml', slots: 2), $dev) === $want, "$dev, slots, numerics 'auto' resolved '$num': $want");
        check($dt(mload($dir, 'ggml'), $dev) === 'Float32', "$dev, one sequence without slots: Float32 (ggml casts it at every step there: slower in Float16)");
        check($dt(mload($dir, 'ggml', slots: 2)->withNumerics('exact'), $dev) === 'Float32', "$dev, numerics 'exact': Float32");
        check(Skein\numerics('auto', "ggml:$dev", 'accuracy') === 'exact', "$dev: 'auto' under prefer 'accuracy' is exact");
        if ($dev === 'ggml-cpu:0') check($want === 'Float16', "ggml-cpu (integer products of Q8_1 activations): Float16 under 'auto'");
    }
    $threw = false;
    try { $dt(mload($dir, 'ggml', slots: 2), Skein\backends()['ggml'][0], ['gdn_state' => 'f32']); } catch (\ValueError) { $threw = true; }
    check($threw, 'gdn_state: a ValueError (the option is gone)');
});

t('generator on every ggml device, its states on the device and each its own destination: a prefill of 3 tokens and steps as on the reference backend, with a context of 32 and of 128 (round 46: a state result computed straight into its destination, the input it was made from, overwrote it before every node had read it; seen on Apple Metal at 128)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', 'ggml');
    foreach ([32, 128] as $len) {
        $run = function (array $opts) use ($m, $len) { $g = new Skein\models\Generator($m, $len, $opts); $g->feed([7, 17, 9]); $t = $g->step(9); $out = [$t]; for ($i = 0; $i < 4; $i++) $out[] = $t = $g->step($t); return $out; };
        $want = $run(['backend' => 'reference']);
        foreach (Skein\devices() as $d) if ($d['backend'] === 'ggml') {
            $got = $run(['backend' => 'ggml', 'device' => $d['name']]);
            check($got === $want, "{$d['name']}, context $len: " . json_encode($got) . ' want ' . json_encode($want));
        }
    }
});

t('round 89: on ggml a context of 256 or more is held in caches of a multiple of 256 positions (ggml flash attention\'s stride), and maxLen still bounds a sequence: a context of 260 takes 260 positions and refuses the 261st, with and without slots; the tokens are the reference backend\'s', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $ref = new Skein\models\Generator(mload($dir, 'reference'), 260, ['backend' => 'reference']);
    $want = iterator_to_array($ref->generate([1, 5, 9, 3], 8), false);
    foreach ([null, 2] as $slots) {
        $g = new Skein\models\Generator(mload($dir, 'ggml', slots: $slots), 260, ['backend' => 'ggml']);
        check(iterator_to_array($g->generate([1, 5, 9, 3], 8), false) === $want, 'the reference\'s tokens, slots ' . var_export($slots, true));
        $g2 = new Skein\models\Generator(mload($dir, 'ggml', slots: $slots), 260, ['backend' => 'ggml']);
        $caught = false;
        $long = array_map(fn($i) => 1 + $i % 7, range(1, 250));
        try { foreach ($g2->generate($long, 12) as $_) {} } catch (OverflowException) { $caught = true; }   // (250 + 11 positions)
        check($caught, 'the 261st position refused, slots ' . var_export($slots, true));
    }
});

t('round 91: on ggml flash attention reads the positions in use rounded up to 256, not the whole cache (option attention_length): a context of 600 (caches of 768) gives the reference backend\'s tokens across positions 256 and 512, one sequence and in slots, and the same with attention_length full', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $prompt = array_map(fn($i) => 1 + ($i * 7) % 13, range(1, 250));
    $ref = new Skein\models\Generator(mload($dir, 'reference'), 600, ['backend' => 'reference']);
    $want = iterator_to_array($ref->generate($prompt, 270), false);   // (to position 520)
    // (the slots case at matmulPrecision 'highest', with Float32 states: this test is about attention_length. At 'high' the prompt's products are
    // not Float32-exact (6e-5 in the logits after the 250 tokens at once on the 3090, the test below) and the slot pools' default Float16 states
    // round at about 2e-5: either is more than the reference's top two are apart at generated token 198 (2.5e-5), which flipped on the 3090)
    foreach ([[null, []], [2, []], [null, ['attention_length' => 'full']]] as [$slots, $o]) {
        $m = $slots === null ? mload($dir, 'ggml') : load($dir, DType::Float32, project: P(), slots: $slots, settings: ['matmulPrecision' => 'highest'])->withStateDtype(DType::Float32);
        $g = new Skein\models\Generator($m, 600, ['backend' => 'ggml'] + $o);
        check(iterator_to_array($g->generate($prompt, 270), false) === $want, 'the reference\'s tokens, slots ' . var_export($slots, true) . ' ' . json_encode($o));
    }
});

t('models (regression): a slot pool\'s logits against one sequence\'s on ggml, the same tokens one at a time: with Float32 states chosen (withStateDtype(), which the Generator keeps for its slot pools), within 4x one sequence\'s own difference from the reference (about 5e-7); with the default Float16 states (the model\'s numerics are not exact there), within 2x the Float16 rounding measured on black (2.03e-5); a prompt of 250 tokens in one slot run within 4x of it at \'highest\' and within 2x the measured rounding of the \'high\' products (5.9e-5). Round 91\'s slots case had the default Float16 states and its token 198, where the reference\'s top two are 2.5e-5 apart, flipped on the 3090', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $toks = array_map(fn($i) => 1 + ($i * 7) % 13, range(1, 300));
    /* the logits after each token: one sequence through step(), a slot pool's sequence through the Generator's own slot runs (one token a run) */
    $one = function (Skein\models\Generator $g) use ($toks) { $r = []; foreach ($toks as $t) { $g->step($t, true); $r[] = flat($g->logits()); } return $r; };
    $slot = fn(Skein\models\Generator $g) => Closure::bind(function () use ($toks) {
        [$s] = $this->acquireSlots(1);
        $seq = (object)['position' => 0, 'slotT' => self::scalar($s), 'posT' => self::scalar(0), 'nextT' => self::scalar(0), 'topV' => null, 'topI' => null, 'logitsT' => null, 'into' => []];
        $r = [];
        foreach ($toks as $t) { $this->runInSlot($seq, [$t], 'logits'); $r[] = flat($seq->logitsT); }
        $this->releaseSlots([$s]);
        return $r;
    }, $g, Skein\models\Generator::class)();
    $diff = function (array $a, array $b) { $d = 0.0; foreach ($a as $i => $row) foreach ($row as $j => $v) $d = max($d, abs($v - $b[$i][$j])); return $d; };
    $state = fn(Skein\models\Generator $g) => (new ReflectionProperty($g, 'model'))->getValue($g)->stateDtype()->name;
    $ref = $one(new Skein\models\Generator(mload($dir, 'reference'), 400, ['backend' => 'reference']));
    $flat = $one(new Skein\models\Generator(mload($dir, 'ggml'), 400, ['backend' => 'ggml']));
    $own = max($diff($flat, $ref), 1e-7);
    $g32 = new Skein\models\Generator(mload($dir, 'ggml', slots: 2)->withStateDtype(DType::Float32), 400, ['backend' => 'ggml']);
    $g16 = new Skein\models\Generator(mload($dir, 'ggml', slots: 2), 400, ['backend' => 'ggml']);
    check($state($g32) === 'Float32' && $state($g16) === 'Float16', 'states: chosen ' . $state($g32) . ', default ' . $state($g16));
    $d32 = $diff($slot($g32), $flat);
    $d16 = $diff($slot($g16), $flat);
    printf("     (one sequence %.2e from the reference; a slot, Float32 states %.2e, Float16 states %.2e from one sequence)\n", $own, $d32, $d16);
    check($d32 <= 4 * $own, sprintf('Float32 states: %.2e from one sequence (one sequence %.2e from the reference)', $d32, $own));
    check($d16 <= 2 * 2.03e-5, sprintf('Float16 states: %.2e from one sequence', $d16));
    /* a prompt of 250 tokens in one slot run (the Generator's prompt pieces), its last logits against the reference's: at 'highest' (Float32
     * products) as exact as one sequence; at the default 'high', within 2x the products' rounding measured on the 3090 (5.9e-5 one sequence,
     * 5.5e-5 in a slot) */
    $prompt = array_slice($toks, 0, 250);
    $r = new Skein\models\Generator(mload($dir, 'reference'), 400, ['backend' => 'reference']);
    foreach ($prompt as $t) $r->step($t, true);
    $want = flat($r->logits());
    $chunk = fn(Skein\models\Generator $g) => Closure::bind(function () use ($prompt) {
        [$s] = $this->acquireSlots(1);
        $seq = (object)['position' => 0, 'slotT' => self::scalar($s), 'posT' => self::scalar(0), 'nextT' => self::scalar(0), 'topV' => null, 'topI' => null, 'logitsT' => null, 'into' => []];
        $this->runInSlot($seq, $prompt, 'logits');
        $this->releaseSlots([$s]);
        return flat($seq->logitsT);
    }, $g, Skein\models\Generator::class)();
    $at = fn(string $prec) => $diff([$chunk(new Skein\models\Generator(load($dir, DType::Float32, project: P(), slots: 2, settings: ['matmulPrecision' => $prec])->withStateDtype(DType::Float32), 400, ['backend' => 'ggml']))], [$want]);
    [$hi, $hst] = [$at('high'), $at('highest')];
    printf("     (the prompt in one slot run: 'high' %.2e, 'highest' %.2e from the reference)\n", $hi, $hst);
    check($hst <= 4 * $own, sprintf("a prompt at once at 'highest': %.2e from the reference (one sequence %.2e)", $hst, $own));
    check($hi <= 2 * 5.9e-5, sprintf("a prompt at once at 'high': %.2e from the reference", $hi));
});

t('generator: generateBatch() (round 98) runs sequences in step: each sequence\'s tokens are those of generate() in a slot of its own, for prompts of different lengths, with a stop token that ends some sequences early, and for more tokens than the device loop queues ahead; it needs slots, enough of them, and is greedy', function () {
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    foreach (isset(Skein\backends()['ggml']) ? ['ggml', 'reference'] : ['reference'] as $backend) {
        $prompts = [[1, 5, 9, 3], [2, 7], [3, 9, 9, 5, 4, 1], [4], [6, 11, 9]];
        $m = mload($dir, $backend, slots: 5);
        $g = new Skein\models\Generator($m, 48, ['backend' => $backend]);
        $want = [];
        foreach ($prompts as $k => $p) $want[$k] = iterator_to_array($g->generate($p, 12), false);
        $collect = function (\Generator $it) { $r = []; $steps = 0; foreach ($it as $toks) { $steps++; foreach ($toks as $k => $t) $r[$k][] = $t; } ksort($r); return [$r, $steps]; };
        [$got, $steps] = $collect($g->generateBatch($prompts, 12));
        check($got === $want && $steps === 12, "$backend: " . json_encode($got) . ' want ' . json_encode($want));
        [$got1] = $collect($g->generateBatch([$prompts[2]], 1));
        check($got1 === [array_slice($want[2], 0, 1)], "$backend: one sequence, one token");
        // a stop token: one that sequence 0 gives at its 4th token; every sequence ends at its first occurrence (included), the others go on
        $stop = [$want[0][3]];
        $cut = array_map(function ($w) use ($stop) { $i = array_search($stop[0], $w, true); return $i === false ? $w : array_slice($w, 0, $i + 1); }, $want);
        [$gots] = $collect($g->generateBatch($prompts, 12, ['stop' => $stop]));
        check($gots === $cut, "$backend, stop {$stop[0]}: " . json_encode($gots) . ' want ' . json_encode($cut));
        check(iterator_to_array($g->generate($prompts[1], 12), false) === $want[1], "$backend: the slots are free again and clean");
        foreach ([[fn() => $collect($g->generateBatch(array_merge($prompts, [[1]]), 2)), Skein\DoesNotFitException::class], [fn() => $collect($g->generateBatch($prompts, 2, ['temperature' => 0.7])), LogicException::class],
            [fn() => $collect((new Skein\models\Generator(mload($dir, $backend), 48, ['backend' => $backend]))->generateBatch($prompts, 2)), LogicException::class]] as $i => [$fn, $class]) {
            $thrown = null;
            try { $fn(); } catch (\Throwable $e) { $thrown = $e; }
            check($thrown instanceof $class, "$backend, misuse $i: " . ($thrown ? get_class($thrown) . ': ' . $thrown->getMessage() : 'nothing thrown'));
        }
    }
});

t('generator: generateBatch() (round 103) of 16 and 32 rows on a GPU, past the first rows-a-pass limit (8): the call runs as pieces of rows, each writing its rows of the call\'s device tensors and reading its rows of them, and gives the tokens of generate() (it failed: the ggml plugin read and wrote no part of a device tensor, the pieces fell back to the reference backend, which cannot decompose gated_delta_rule without its sizes: "the number of tokens of gated_delta_rule() must be known")', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu')))[0] ?? null;
    if (!$gpu) { echo "  (skipped: no ggml GPU)\n"; return; }
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    foreach ([16, 32] as $n) {
        // (rows a pass held at 8: every call of more rows runs in pieces; the tokens are those of calls of 8 rows, as a pass of 8 computes a row
        // the same whichever rows share it. Not generate()'s: one row alone and 8 rows differ by rounding, and the tiny model has near ties)
        $g = new Skein\models\Generator(mload($dir, 'ggml', slots: $n, settings: ['maxBatch' => 8]), 32, ['backend' => 'ggml', 'device' => $gpu]);
        $prompts = array_map(fn($k) => [1 + ($k * 7) % 100], range(0, $n - 1));
        $collect = function (iterable $it, int $base = 0) { $r = []; foreach ($it as $toks) foreach ($toks as $k => $t) $r[$base + $k][] = $t; ksort($r); return $r; };
        $want = [];
        foreach (array_chunk($prompts, 8) as $c => $ps) $want += $collect($g->generateBatch($ps, 4), 8 * $c);
        $got = $collect($g->generateBatch($prompts, 4));
        check(count($got) === $n && $got === $want, "$n rows: " . json_encode($got) . ' want ' . json_encode($want));
    }
});

/* (compiler 4, regression) generateBatch() of 20 rows on a GPU with its token tables on the device: the call runs in pieces (more rows than a pass
 * takes), and each step's pieces take their embedding rows by rows of the device tensor the step before wrote. ggml checks take()'s indices before
 * a run, and of a device tensor it knew only the whole tensor's proven range: a piece's rows were not readable and their range was dropped, so the
 * run was handed back to the reference backend, which copied every slot pool to host memory (SkeinApp's Qwen3-0.6B at 20 slots of 10,240
 * positions: past the 40 GB cap, killed) and then failed on its device destination ("the tensors are not on host memory"). Now the ranges of
 * integers uploaded from the host are kept, a piece's write keeps the union of ranges, a piece's rows are checked by them (or read where they are),
 * and a hand-back whose inputs or destinations it cannot hold in host memory is refused with the backend's reason. llama-tiny, 20 slots */
t('generator: generateBatch() of 20 rows on a GPU runs in pieces on the device, its token rows checked where they are, never handed to the reference backend (compiler 4)', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda')))[0] ?? null;
    if (!$gpu) { echo "  (skipped: no ggml-cuda device)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $p = new Skein\Project(["ggml:$gpu"]);
    $g = new Skein\models\Generator(load($dir, project: $p, slots: 20), 64, ['backend' => 'ggml', 'device' => $gpu]);
    $refCopies = fn() => preg_match('/for the reference backend: (\d+) tensors/', $p->explain(), $mm) ? (int)$mm[1] : 0;
    $prompts = array_map(fn($k) => [1 + ($k * 7) % 100, 3 + $k], range(0, 19));
    $collect = function (iterable $it, int $base = 0) { $r = []; foreach ($it as $toks) foreach ($toks as $k => $t) $r[$base + $k][] = $t; ksort($r); return $r; };
    $want = [];
    foreach (array_chunk($prompts, 4) as $c => $ps) $want += $collect($g->generateBatch($ps, 6), 4 * $c);   // (4 rows a call: one pass, no pieces)
    $a0 = $refCopies();
    $got = $collect($g->generateBatch($prompts, 6));
    $a1 = $refCopies();
    check(count($got) === 20 && count(array_filter($got, fn($r) => count($r) === 6)) === 20, '20 rows of 6 tokens: ' . json_encode($got));
    $same = count(array_filter(array_keys($got), fn($k) => $got[$k] === $want[$k]));
    check($same >= 18, "the rows' tokens those of calls of 4 rows (near ties aside): $same of 20");
    check($a1 === $a0, "no tensor copied to host memory for the reference backend: $a0 before, $a1 after");
});

t('generator: slot pools: a slot is reused by the next sequence; 7 concurrent sequences over 3 slots all complete, take their slots first come first served, and equal their runs alone; a pool of no slot fails at once; a model loaded with other slots makes a generator of that many', function () {
    $backend = isset(Skein\backends()['ggml']) ? 'ggml' : 'reference';   // (ggml: its batch form permutes 5 dimensions, round 38)
    $m = mload(__DIR__ . '/data/qwen3_5-tiny', $backend);
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $prompts = array_map(fn($k) => [1 + $k, 5 + 2 * $k, 9, 3 + $k], range(0, 6));
    $solo = new Skein\models\Generator($m, 32, ['backend' => $backend]);
    $want = [];
    foreach ($prompts as $k => $p) {
        $solo->reset();
        $want[$k] = iterator_to_array($solo->generate($p, 6), false);
        $greedy[$k] = greedy_with_gaps($m, $p, 6, ['backend' => $backend]);   // (the gaps between the two best logits: near-ties, below)
    }
    // (e) one slot, sequences one after another: each starts from a clean slot (the recurrent states zero again at position 0)
    $one = new Skein\models\Generator(mload($dir, $backend, slots: 1), 32, ['backend' => $backend]);
    foreach ([0, 1, 0] as $k) check(iterator_to_array($one->generate($prompts[$k], 6), false) === $want[$k], "slot reused by sequence $k");
    // 7 fibers over 3 slots, prefer 'speed' (dynamic batching): the first three start, the others wait for a slot, in the order they came
    // (compiler 4, item ii) twice, the order read in the second: in the first, a sequence whose run is of a shape not compiled yet waits for its
    // compile on the compile thread while a later one whose shape is compiled goes on, so its first token can come later than the next one's
    $g = new Skein\models\Generator(mload($dir, $backend, slots: 3, settings: ['prefer' => 'speed']), 32, ['backend' => $backend]);
    foreach ([1, 2] as $round) {
        $first = new ArrayObject();
        [$res] = run_fibers(array_map(fn($k) => function () use ($g, $prompts, $k, $first) {
            $out = [];
            foreach ($g->generate($prompts[$k], 6) as $t) { if (!$out) $first[] = $k; $out[] = $t; }
            return $out;
        }, range(0, 6)));
    }
    $first = $first->getArrayCopy();
    // regression (round 46): step() and feed() on a pool's Generator failed with 'Typed property ... $positionT must not be accessed before initialization'
    try { $g->step(1); check(false, 'step() on a slot pool'); } catch (LogicException $e) { check(str_contains($e->getMessage(), 'a model loaded without slots'), $e->getMessage()); }
    // equal to the runs alone, but for a near-tie: a batched product may sum in another order than a single row's (ggml-metal's matrix-vector
    // kernels: every row count above 1 differs from 1 in the last bits; round 46), and greedy decoding may then take the other of two tied tokens
    // (README-PHP.md: batched results are bit-identical only with prefer 'accuracy')
    $alone = function (array $res) use ($want, $greedy) {
        foreach ($res as $k => $got) {
            [$gw, $gaps, $tops] = $greedy[$k];
            $why = Skein\models\internal\greedy_agrees($want[$k], $gw, $gaps, $tops, DType::Float32) ?? Skein\models\internal\greedy_agrees($got, $gw, $gaps, $tops, DType::Float32);
            check($why === null, "sequence $k equal to its run alone: $why: " . json_encode($got) . ' want ' . json_encode($want[$k]));
        }
    };
    $alone($res);
    check(array_values(array_filter($first, fn($k) => $k >= 3)) === [3, 4, 5, 6], 'the waiting sequences start in the order they came: ' . json_encode($first));
    check($g->admitted === 14, 'every sequence took a slot, in both rounds');
    $st = $g->stats()['batching'];
    // (compiler 4, item 1+4) with the flat token batch the sequences share its passes: passes of several sequences' rows
    $fl = $g->stats()['flat'] ?? null;
    if ($backend === 'ggml') check($fl ? $fl['coalesced_passes'] > 0 && $fl['rows'] > $fl['passes'] : $st['enabled'] && $st['coalesced_calls'] > $st['coalesced_runs'], 'coalesced: ' . json_encode($fl ?? $st));
    check($g->stats()['plans'][0]['policy']['prefer'] === 'speed', 'the model\'s prefer');
    // a model loaded with two slots: two slots, and the same tokens
    $g2 = new Skein\models\Generator(mload($dir, $backend, slots: 2, settings: ['prefer' => 'speed']), 32, ['backend' => $backend]);
    [$res] = run_fibers(array_map(fn($k) => fn() => iterator_to_array($g2->generate($prompts[$k], 6), false), range(0, 3)));
    check($g2->slots === 2, 'slots 2: ' . $g2->slots . ' slots');
    $alone($res);
    try { new Skein\models\Generator($m, 32, ['backend' => $backend, 'slots' => 2]); check(false, 'option slots accepted'); } catch (InvalidArgumentException $e) { check(str_contains($e->getMessage(), 'setting of the model'), $e->getMessage()); }
    try { new Skein\models\Generator(mload($dir, $backend, slots: 0), 32, ['backend' => $backend]); check(false, 'no DoesNotFitException'); } catch (Skein\DoesNotFitException $e) { check(str_contains($e->getMessage(), 'slot'), $e->getMessage()); }
});

t('generator: a prompt of 400 tokens at prefer \'accuracy\' (exact Float32 products in parts of 8 rows on devices whose batched products are below \'high\') compiles and gives the reference backend\'s tokens, on every ggml device (round 49: the plan\'s graph ran out of room for the parts and ggml aborted the process from 300 tokens on ggml-cuda)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $prompt = array_map(fn($i) => ($i * 7 + 3) % 100, range(1, 400));
    $want = iterator_to_array((new Skein\models\Generator(load(__DIR__ . '/data/llama-tiny', project: P()), 512, ['backend' => 'reference']))->generate($prompt, 4), false);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $got = iterator_to_array((new Skein\models\Generator(load(__DIR__ . '/data/llama-tiny', project: P()), 512, ['backend' => 'ggml', 'device' => $d]))->generate($prompt, 4), false);
        check($got === $want, "$d: " . json_encode($got) . ' want ' . json_encode($want));
    }
});

t('round 84: the Generator on pjrt keeps its states on the device (in host memory, Qwen3.5-0.8B sent about 22 MB up and down at every step: 9 tokens/s, then 155): qwen3_5-tiny and llama-tiny give the reference\'s tokens, prefill in chunks and one token at a time, and their states are on a pjrt device', function () {
    if (empty(Skein\backends()['pjrt'])) { echo "     (skipped: no pjrt backend)\n"; return; }
    foreach (['qwen3_5-tiny', 'llama-tiny'] as $name) {
        $tok = [];
        foreach (['reference', 'pjrt'] as $backend) {
            $m = load(__DIR__ . "/data/$name", project: new Skein\Project(), settings: ['matmulPrecision' => 'high']);
            $g = new Skein\models\Generator($m, 32, ['backend' => $backend, 'prefillChunk' => 2]);
            $tok[$backend] = iterator_to_array($g->generate([5, 17, 3, 9, 1], 8), false);
            if ($backend === 'pjrt') {
                $st = (new ReflectionProperty($g, 'state'))->getValue($g);
                foreach ($st as $k => $t) check($t->buffer->device instanceof Skein\pjrt\Device, "$name: the state $k is on " . get_class($t->buffer->device) . ', not a pjrt device');
            }
        }
        check($tok['pjrt'] === $tok['reference'], "$name on pjrt: the tokens " . json_encode($tok['pjrt']) . ', the reference\'s ' . json_encode($tok['reference']));
    }
});

t('round 67: a language model\'s token embedding, a table the step graph only looks rows up in (an untied model: qwen3_5-tiny), stays in host memory on every GPU device and on pjrt: the reference backend\'s tokens (cleanup 6: the option lookup_tables: "device" that kept the table on the device for the comparison is gone), prefill in chunks and one token at a time, a slot pool too; explain() says where it is and how often it is read. A tied model (llama-tiny: the table is also the output\'s product) is as before: the table stays on the device, explain() says why', function () {
    $targets = [];
    $unified = [];   // (a device that is host memory, Apple's GPUs: nothing to keep out)
    foreach (Skein\devices() as $x) if ($x['host_accessible']) $unified[$x['backend'] . ':' . $x['name']] = true;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !isset($unified["ggml:$d"])) $targets[] = ['ggml', $d];
    if (!empty(Skein\backends()['pjrt'])) $targets[] = ['pjrt', null];
    if (!$targets) { echo "     (skipped: no device with memory of its own)\n"; return; }
    foreach (['qwen3_5-tiny' => false, 'llama-tiny' => true] as $name => $tied) {
        foreach ($targets as [$backend, $dev]) {
            $at = $dev ?? $backend;
            $runs = [];
            foreach (['host' => ['backend' => $backend] + ($dev ? ['device' => $dev] : []), 'device' => ['backend' => 'reference']] as $mode => $extra) {
                foreach ([null, 2] as $slots) {
                    $proj = new Skein\Project();
                    $m = load(__DIR__ . "/data/$name", project: $proj, slots: $slots, settings: ['matmulPrecision' => 'high']);
                    $g = new Skein\models\Generator($m, 32, $extra + ['prefillChunk' => 2]);
                    $runs[$mode][] = iterator_to_array($g->generate([5, 17, 3, 9, 1], 8), false);
                    if ($slots === null) {
                        $runs[$mode][] = [$g->step(7), $g->step(11)];
                        $mem[$mode] = array_sum(array_map(fn($g) => array_sum(array_column($g['memory'], 'weights')), $proj->memory()['graphs']));
                        $ex[$mode] = $proj->explain();
                    }
                }
            }
            check($runs['host'] === $runs['device'], "$name on $at: the tokens " . json_encode($runs['host']) . ' with the table in host memory, ' . json_encode($runs['device']) . ' on the reference backend');
            $bytes = 128 * 64 * 4;
            if ($tied) {
                check(!str_contains($ex['host'], 'only looked up in'), "$name on $at: tied, no table in host memory\n" . $ex['host']);
                check(str_contains($ex['host'], "(128 x 64 Float32, 32.0 KB) is on") && str_contains($ex['host'], 'with the work: the graph also reads it in a'), "$name on $at: explain() says why the tied table stays\n" . $ex['host']);
            } else {
                // (round 96) a device that reads host memory mapped (ggml-cuda) takes the rows where they are: no lookup on the host, so no rate
                check(preg_match('/A table only looked up in \(128 x 64 Float32, 32\.0 KB\) stays in host memory(.*Measured over (\d+) runs: ([\d.]+) rows|: \S+ reads the rows each run takes where they are \(the table mapped for the device)/', $ex['host']) === 1, "$name on $at: explain() names the table in host memory, and its rate or that the device reads it mapped\n" . $ex['host']);
            }
        }
    }
});

t('round 68: the Generator option embedInGraph is deprecated (the lookup-table rule keeps tables only looked up in, block-quantised ones too, in host memory): false still gives the same tokens, with an E_USER_DEPRECATED notice; leaving it out gives none', function () {
    $m = load(__DIR__ . '/data/qwen3_5-tiny', project: P());
    $notes = [];
    set_error_handler(function (int $no, string $msg) use (&$notes) { $notes[] = [$no, $msg]; return true; }, E_USER_DEPRECATED);
    try {
        $old = iterator_to_array((new Skein\models\Generator($m, 32, ['backend' => 'reference', 'embedInGraph' => false]))->generate([5, 17, 3], 6), false);
        $n = count($notes);
        $new = iterator_to_array((new Skein\models\Generator($m, 32, ['backend' => 'reference']))->generate([5, 17, 3], 6), false);
    } finally {
        restore_error_handler();
    }
    check($old === $new, 'the same tokens: ' . json_encode($old) . ' ' . json_encode($new));
    check($n === 1 && $notes[0][0] === E_USER_DEPRECATED && str_contains($notes[0][1], 'embedInGraph is deprecated'), 'one deprecation notice: ' . json_encode($notes));
    check(count($notes) === 1, 'none without the option: ' . json_encode($notes));
});

t('round 100: rope_freq_factors() reads a configuration\'s rotary scaling: none and default give null, linear divides every frequency by its factor, llama3 its own divisors; another type (dynamic) is refused (ignored, Gemma 3\'s linear 8 ran unscaled); the tiny Llama with linear 1 is the tiny Llama', function () {
    check(Skein\models\rope_freq_factors(16, 1e4, null) === null && Skein\models\rope_freq_factors(16, 1e4, ['rope_type' => 'default', 'rope_theta' => 1e4]) === null, 'none');
    check(flat(Skein\models\rope_freq_factors(16, 1e4, ['rope_type' => 'linear', 'factor' => 8.0])) === array_fill(0, 8, 8.0), 'linear');
    check(Skein\models\rope_freq_factors(16, 1e4, ['type' => 'linear', 'factor' => 1.0]) === null, 'linear 1');
    check(count(flat(Skein\models\rope_freq_factors(16, 5e5, ['rope_type' => 'llama3', 'factor' => 8.0, 'low_freq_factor' => 1.0, 'high_freq_factor' => 4.0, 'original_max_position_embeddings' => 8192]))) === 8, 'llama3');
    try { Skein\models\rope_freq_factors(16, 1e4, ['rope_type' => 'dynamic', 'factor' => 4.0]); check(false, 'dynamic accepted'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), "'dynamic' is not supported"), $e->getMessage()); }
    /* (archs round 7) YaRN as transformers' _compute_yarn_parameters writes it (gpt-oss: 64 dimensions, base 150000, factor 32, beta 32 and 1, 4096 original positions): the divisors of the frequencies */
    $rs = ['rope_type' => 'yarn', 'factor' => 32.0, 'beta_fast' => 32.0, 'beta_slow' => 1.0, 'original_max_position_embeddings' => 4096];
    $dim = 64; $theta = 150000.0; $got = flat(Skein\models\rope_freq_factors($dim, $theta, $rs));
    $corr = fn($n) => ($dim * log(4096 / ($n * 2 * M_PI))) / (2 * log($theta));
    [$lo, $hi] = [max(floor($corr(32)), 0), min(ceil($corr(1)), $dim - 1)];
    $worst = 0.0;
    for ($i = 0; $i < $dim / 2; $i++) {
        $pos = $theta ** (2 * $i / $dim); $extrap = 1 / $pos; $interp = 1 / (32 * $pos);
        $ramp = min(1, max(0, ($i - $lo) / ($hi - $lo)));
        $inv = $interp * $ramp + $extrap * (1 - $ramp);   // (extrapolation factor 1 - ramp)
        $worst = max($worst, abs($extrap / $inv - $got[$i]) / $got[$i]);
    }
    check($worst < 1e-5 && abs($got[0] - 1.0) < 1e-6 && abs($got[31] - 32.0) < 1e-4, "yarn divisors differ by $worst, first {$got[0]}, last {$got[31]}");
    check(abs(Skein\models\rope_attn_factor(['rope_scaling' => $rs]) - (1 + 0.1 * log(32))) < 1e-12 && Skein\models\rope_attn_factor(['rope_scaling' => ['rope_type' => 'linear', 'factor' => 8.0]]) === 1.0, 'attention factor');
    $dir = __DIR__ . '/data/llama-tiny';
    $exp = json_decode(file_get_contents("$dir/expected.json"), true);
    $m = load($dir, project: P());
    $scaled = function (float $f) use ($m, $exp) {
        $c = $m->config; $c['rope_parameters'] = ['rope_type' => 'linear', 'factor' => $f, 'rope_theta' => 10000.0];
        $g = new Skein\models\Generator(new Skein\models\Llama($m->weights, $c, project: P()), 16, ['backend' => 'reference']);
        foreach ($exp['tokens'] as $i => $t) if ($i === count($exp['tokens']) - 1) $g->step($t, true); else $g->step($t);
        return flat($g->logits());
    };
    close($scaled(1.0), $exp['last_logits'], 2e-4, 'linear 1');
    $l4 = $scaled(4.0);
    check(max(array_map(fn($a, $b) => abs($a - $b), $l4, $exp['last_logits'])) > 1e-3, 'linear 4 changes the logits');
});

t('round 100: Llama 3.1 8B (LLAMA31_DIR: the BF16 checkpoint; LLAMA31_GGUF: the same converted to a BF16 GGUF; SKEIN_LLAMA_GREEDY) at a context of about 16,000 tokens, where Llama 3\'s rotary scaling decides the low frequencies: teacher-forced along llama.cpp\'s greedy tokens (on the GPU), every token llama.cpp\'s or a near-tie of its, the logits within 1% of its top; without the scaling they leave it', function () {
    $dir = getenv('LLAMA31_DIR') ?: ''; $gg = getenv('LLAMA31_GGUF') ?: ''; $lg = getenv('SKEIN_LLAMA_GREEDY') ?: '';
    if (!is_dir($dir) || !is_file($gg) || !$lg || !isset(Skein\backends()['ggml'])) { echo "     (skipped: set LLAMA31_DIR, LLAMA31_GGUF and SKEIN_LLAMA_GREEDY, with the ggml plugin)\n"; return; }
    ini_set('memory_limit', '-1');   // (the tokenizer of a 128k vocabulary and a 16,000-token prompt)
    $text = '';   // real text: this repository's documentation, read until about 16,000 tokens
    foreach (array_merge(glob(__DIR__ . '/../../../../docs/*/*.md'), glob(__DIR__ . '/../../../../*.md')) as $f) $text .= file_get_contents($f) . "\n";
    $tok = Skein\tokenizers\load($dir);
    $ids = array_slice($tok->encode(substr($text, 0, 120000), true), 0, 16000);
    $n = 12;
    $o = json_decode(shell_exec('NGL=99 UBATCH=512 ' . escapeshellarg($lg) . ' ' . escapeshellarg($gg) . " $n ids:" . implode(',', $ids) . ' 2>/dev/null'), true);
    check(is_array($o) && count($o['prompt']) === 16000, 'llama.cpp ran the 16,000-token prompt');
    $p = new Skein\Project();
    $run = function (array $config) use ($dir, $ids, $o, $n, $p) {
        $m = new Skein\models\Llama(new Skein\safetensors\Weights($dir), $config, DType::Float32, cacheDtype: DType::BFloat16, project: $p, numerics: 'auto', weightDtype: DType::BFloat16);
        $gen = new Skein\models\Generator($m, count($ids) + $n + 8, ['backend' => 'ggml', 'device' => Skein\backends()['ggml'][0]]);
        $gen->feed(array_slice($ids, 0, -1));
        $seq = array_merge($ids, array_column($o['ids'], 0));
        $r = [];
        for ($k = 0; $k < $n; $k++) {
            $gen->step($seq[count($ids) - 1 + $k], true);
            $l = $gen->logits()->jsonSerialize()[0];
            $r[] = [$l[$o['ids'][$k][0]] - $o['ids'][$k][2], array_search(max($l), $l)];
        }
        return $r;
    };
    $cfg = Skein\models\internal\config($dir);
    check(($cfg['rope_scaling']['rope_type'] ?? '') === 'llama3', 'a Llama 3 rotary scaling in config.json');
    $top = array_sum(array_map('abs', array_column($o['ids'], 2))) / $n;
    $with = $run($cfg);
    gc_collect_cycles();
    $mean = array_sum(array_map('abs', array_column($with, 0))) / $n;
    check($mean < 0.01 * $top, sprintf('the logits differ from llama.cpp\'s by %.3f on average (top logits %.1f)', $mean, $top));
    foreach ($with as $k => [, $best]) check($best === $o['ids'][$k][0] || $o['ids'][$k][3] <= 2 * 2 ** (floor(log(abs($o['ids'][$k][2]), 2)) - 7), "step $k: $best, llama.cpp {$o['ids'][$k][0]} by {$o['ids'][$k][3]}");
    unset($cfg['rope_scaling']);
    $without = $run($cfg);
    $mean0 = array_sum(array_map('abs', array_column($without, 0))) / $n;
    check($mean0 > 3 * $mean, sprintf('without the scaling the logits differ by %.3f on average, with it by %.3f', $mean0, $mean));
});

t('round 100: Llama 3.2 1B (LLAMA_1B_DIR, BF16) with BFloat16 and Float32 caches, prefilled in chunks of 512 to 2,300 and 4,000 positions, on every ggml device: its logits as with Float16 caches (ggml-cuda converted those caches for flash attention into memory sized at the first chunk\'s length: NaN from about 2,300 positions; ggml-vulkan read a cut mask at its row length)', function () {
    $dir = getenv('LLAMA_1B_DIR') ?: '';
    if (!is_dir($dir) || !isset(Skein\backends()['ggml'])) { echo "     (skipped: set LLAMA_1B_DIR to a Llama 3.2 1B checkpoint, with the ggml plugin)\n"; return; }
    ini_set('memory_limit', '-1');
    $text = '';
    foreach (array_merge(glob(__DIR__ . '/../../../../docs/*/*.md'), glob(__DIR__ . '/../../../../*.md')) as $f) $text .= file_get_contents($f) . "\n";
    $ids = array_slice(Skein\tokenizers\load($dir)->encode(substr($text, 0, 40000), true), 0, 4000);
    $cfg = Skein\models\internal\config($dir);
    $p = new Skein\Project();
    foreach (Skein\backends()['ggml'] as $dev) {
        if (str_starts_with($dev, 'ggml-rpc') || str_starts_with($dev, 'ggml-cpu')) continue;   // (the CPU: minutes for 4,000 positions; it reads the strides)
        $logits = [];
        foreach (['Float16', 'BFloat16', 'Float32'] as $c) {
            $m = new Skein\models\Llama(new Skein\safetensors\Weights($dir), $cfg, DType::Float32, cacheDtype: constant(DType::class . "::$c"), project: $p, numerics: 'auto', weightDtype: DType::BFloat16);
            foreach ([2300, 4000] as $len) {
                $g = new Skein\models\Generator($m, $len + 16, ['backend' => 'ggml', 'device' => $dev, 'prefillChunk' => 512]);
                $g->feed(array_slice($ids, 0, $len - 1));
                $g->step($ids[$len - 1], true);
                $logits[$c][$len] = $g->logits()->jsonSerialize()[0];
                unset($g); gc_collect_cycles();
            }
        }
        foreach (['BFloat16', 'Float32'] as $c) foreach ([2300, 4000] as $len) {
            $a = $logits[$c][$len]; $b = $logits['Float16'][$len];
            check(!array_filter($a, 'is_nan'), "$dev, $c caches, $len positions: NaN logits");
            $d = array_sum(array_map(fn($x, $y) => abs($x - $y), $a, $b)) / count($a);
            check($d < 0.05 && array_search(max($a), $a) === array_search(max($b), $b), "$dev, $c caches, $len positions: the logits differ from the Float16 caches' by $d on average");
        }
    }
});

t('round 100: a model and its Generator are freed when their last reference goes, without PHP\'s cycle collector (Llama and Qwen3.5 classes, generate, generateBatch, a project\'s model; on the reference backend and every ggml device), and so is every expression one of whose results is itself (AddRmsNorm ->norm, Svd ->u, Qr, Checkpoint ...) or whose constructor gives a closure to a Scan or CustomVjp: a cycle among them (the Generator\'s step-graph closure holding $this, AddRmsNorm\'s $this->norm = $this, Qr\'s Scan closure bound to $this) kept a loaded model\'s device memory until the collector ran', function () {
    $was = gc_enabled();
    gc_disable();
    try {
        gc_collect_cycles();
        $dead = function (string $what, callable $make) {   // $make() gives the objects: no reference outside it
            $objs = $make();
            $refs = array_map(fn($o) => WeakReference::create($o), $objs);
            $objs = [];
            $alive = array_filter(array_map(fn($r) => $r->get() ? get_class($r->get()) : null, $refs));
            check(!$alive, "$what: still alive after the last reference went: " . implode(', ', $alive));
            check(($n = gc_collect_cycles()) === 0, "$what: $n objects were in reference cycles");
        };
        $backends = ['reference' => null];
        foreach (Skein\backends()['ggml'] ?? [] as $dev) $backends["ggml $dev"] = $dev;
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            $dir = __DIR__ . "/data/$name";
            foreach ($backends as $label => $dev) {
                $opts = $dev === null ? ['backend' => 'reference'] : ['backend' => 'ggml', 'device' => $dev];
                $dead("$name $label generate", function () use ($dir, $opts) {
                    $m = Skein\models\load($dir); $g = new Skein\models\Generator($m, 64, $opts);
                    iterator_to_array($g->generate([1, 2, 3], 3), false);
                    return [$m, $g];
                });
                $dead("$name $label generateBatch", function () use ($dir, $opts) {
                    $m = Skein\models\load($dir, slots: 2); $g = new Skein\models\Generator($m, 64, $opts);
                    foreach ($g->generateBatch([[1, 2, 3], [4, 5]], 3) as $x) {}
                    return [$m, $g];
                });
            }
            $dead("$name in a project", function () use ($dir) {
                $p = new Skein\Project(); $m = $p->load($dir, 'a', 'interactive'); $g = new Skein\models\Generator($m, 64, ['backend' => 'reference']);
                iterator_to_array($g->generate([1, 2, 3], 3), false);
                return [$p, $m, $g];
            });
        }
        $x = new Skein\Input('x', DType::Float32, [4, 4]);
        $n = new Skein\AddRmsNorm($x, $x, new Skein\Input('w', DType::Float32, [4]));
        check(isset($n->norm) && $n->norm === $n && $n->sum instanceof Skein\Expression, 'AddRmsNorm ->norm is itself, ->sum the sum');
        $s = new Skein\linalg\Svd($x);
        check($s->u === $s, 'Svd ->u is itself');
        unset($n, $s);
        $q = new Skein\linalg\Qr($x, 'r');
        check($q->r === $q && $q->q === null, 'Qr mode r: ->r is itself');
        $c = new Skein\Checkpoint(static fn(array $v) => ['a' => $v['a'] * 2, 'b' => $v['b'] + 1], ['a' => $x, 'b' => $x]);
        check($c->carries['a'] === $c && $c->carries['b'] instanceof Skein\Expression && array_keys($c->carries) === ['a', 'b'], 'Checkpoint ->carries: itself first');
        unset($q, $c);
        $dead('AddRmsNorm', fn() => [new Skein\AddRmsNorm($x, $x, new Skein\Input('w', DType::Float32, [4]))]);
        $dead('Svd', fn() => [new Skein\linalg\Svd($x), new Skein\linalg\Svd(new Skein\Input('y', DType::Float32, [3, 4]))]);
        $dead('Qr', fn() => [new Skein\linalg\Qr($x), new Skein\linalg\Qr($x, 'r')]);
        $dead('Eigh, Sort, Det, Pinv, StopGradient', fn() => [new Skein\linalg\Eigh($x), new Skein\Sort($x, -1, true), new Skein\linalg\Det($x), new Skein\linalg\Pinv($x), new Skein\StopGradient($x)]);
        $dead('Checkpoint', fn() => [new Skein\Checkpoint(static fn(array $v) => ['a' => $v['a'] * 2], ['a' => $x])]);
    } finally {
        if ($was) gc_enable();
    }
});

t('round 101: generate() takes the first token from the prompt\'s last chunk (its last row), not from a run of the last token alone: the tokens of feed() and step() as before, one run fewer a generate(); slot pools alike, greedy and sampled', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $backend = isset(Skein\backends()['ggml']) ? 'ggml' : 'reference';
    $prompt = [5, 17, 3, 42, 8, 99, 1, 23, 7, 11, 2];
    // the runs of the graphs that hold the model's states (the decoder's; with slot pools also the padded graph of prompt pieces, compiler round 4,
    // item 0, over the same pools): a device sampler is a graph of its own, a run a token, with a state of a few bytes
    $runs = function (Skein\Project $p) {
        $st = fn(array $gr) => max([0, ...array_column($gr['memory'], 'state')]);
        $big = max([0, ...array_map($st, $p->memory()['graphs'])]);
        return array_sum(array_map(fn($gr) => $st($gr) * 2 >= $big ? $gr['runs'] : 0, $p->memory()['graphs']));
    };
    foreach ([null, 2] as $slots) {
        foreach ([[], ['temperature' => 0.8, 'seed' => 7]] as $sampling) {
            foreach ([4, 512] as $chunk) {   // (4: the prompt in chunks, the last one 3 tokens)
                $p = new Skein\Project();
                $m = load($dir, DType::Float32, project: $p, slots: $slots);
                $g = new Skein\models\Generator($m, 64, ['backend' => $backend, 'prefillChunk' => $chunk]);
                $got = iterator_to_array($g->generate($prompt, 6, $sampling), false);
                $n = $runs($p);
                $want = intdiv(count($prompt) - 1, $chunk) + 1 + 5;   // the prompt's chunks, then 5 steps
                $what = ($slots ? 'slots' : 'one sequence') . ', chunk ' . $chunk . ($sampling ? ', sampled' : ', greedy');
                check(count($got) === 6 && $n === $want, "$what: " . count($got) . " tokens in $n runs (want 6 in $want)");
                if ($slots === null && !$sampling) {   // the old way: the prompt but its last token fed, then the last token alone
                    $q = new Skein\models\Generator(load($dir, DType::Float32), 64, ['backend' => $backend, 'prefillChunk' => $chunk]);
                    $q->feed(array_slice($prompt, 0, -1));
                    $old = [$q->step(end($prompt))];
                    for ($i = 1; $i < 6; $i++) $old[] = $q->step($old[$i - 1]);
                    check($old === $got, "$what: " . json_encode($got) . ' instead of ' . json_encode($old));
                    $greedy ??= $got;
                }
                if ($slots !== null && !$sampling) check($got === $greedy, "$what: " . json_encode($got) . ' instead of ' . json_encode($greedy));
            }
        }
    }
});

t('round 102: a Llama 3.1 GGUF (LLAMA31_Q4_GGUF; LLAMA31_DIR: the checkpoint) scales its rotary frequencies once, by its rope_freqs, the same factors as the checkpoint\'s rope_scaling gives (rope_freq_factors()), and its configuration carries no second scaling', function () {
    $dir = getenv('LLAMA31_DIR') ?: ''; $gg = getenv('LLAMA31_Q4_GGUF') ?: '';
    if (!is_dir($dir) || !is_file($gg)) { echo "     (skipped: set LLAMA31_DIR and LLAMA31_Q4_GGUF)\n"; return; }
    $w = new Skein\gguf\Weights($gg);
    $c = $w->config();
    check(!isset($c['rope_scaling']) && !isset($c['rope_parameters']), 'the GGUF configuration also has a rotary scaling: ' . json_encode($c['rope_scaling'] ?? $c['rope_parameters'] ?? null));
    check($w->has('model.rope_freqs.weight'), 'no rope_freqs in the GGUF');
    $a = (new Skein\Contiguous($w->converted('model.rope_freqs.weight', DType::Float32)))->compute()->toArray();
    $cb = json_decode(file_get_contents("$dir/config.json"), true);
    $ff = Skein\models\rope_freq_factors(128, (float)$cb['rope_theta'], $cb['rope_scaling']);
    $b = ($ff instanceof Buffers\Tensor ? $ff : (new Skein\Contiguous($ff))->compute())->toArray();
    check(count($a) === count($b), count($a) . ' factors against ' . count($b));
    $worst = 0.0;
    foreach ($a as $i => $v) $worst = max($worst, abs($v - $b[$i]) / $v);
    check($worst < 1e-6, "rope_freqs and rope_freq_factors() differ by $worst");
    check(min($a) === 1.0 && max($a) === 8.0, 'the factors are divisors from 1 to the scaling factor 8: ' . min($a) . ' .. ' . max($a));
});

foreach (['qwen3_vl', 'qwen2_5_vl'] as $vl) {
    t("models: (archs round 6) the text model of a $vl checkpoint (a multimodal model's layout and configuration) runs as the Llama it is: llama-tiny's tensors under the $vl names give transformers' logits and greedy tokens", function () use ($vl) {
        $src = __DIR__ . '/data/llama-tiny';
        $d = sys_get_temp_dir() . "/skein-$vl-" . getmypid();
        @mkdir($d);
        register_shutdown_function(function () use ($d) { array_map('unlink', glob("$d/*")); @rmdir($d); });
        $raw = file_get_contents("$src/model.safetensors");
        $n = unpack('P', substr($raw, 0, 8))[1];
        $h = json_decode(substr($raw, 8, $n), true);
        if ($vl === 'qwen3_vl') {   /* the language model under model.language_model., a vision tower's tensor next to it */
            $h2 = [];
            foreach ($h as $k => $v) $h2[str_starts_with($k, 'model.') ? 'model.language_model.' . substr($k, 6) : $k] = $v;
            $h = $h2;
        }
        $hj = json_encode($h);
        $hj .= str_repeat(' ', (8 - strlen($hj) % 8) % 8);
        file_put_contents("$d/model.safetensors", pack('P', strlen($hj)) . $hj . substr($raw, 8 + $n));
        $c = json_decode(file_get_contents("$src/config.json"), true);
        unset($c['rope_parameters']);
        if ($vl === 'qwen3_vl') {
            $c['model_type'] = 'qwen3_vl_text';
            $c['rope_theta'] = 10000.0;
            $c['rope_scaling'] = ['mrope_interleaved' => true, 'mrope_section' => [2, 3, 3], 'rope_type' => 'default'];
            $c = ['model_type' => 'qwen3_vl', 'tie_word_embeddings' => true, 'text_config' => $c];
        } else {
            $c['model_type'] = 'qwen2_5_vl';
            $c['rope_theta'] = 10000.0;
            $c['rope_scaling'] = ['type' => 'mrope', 'mrope_section' => [2, 3, 3]];
        }
        file_put_contents("$d/config.json", json_encode($c));
        copy("$src/expected.json", "$d/expected.json");
        [$logits, $greedy, $exp] = run_tiny($d, 'reference');
        close($logits, $exp['last_logits'], 2e-4, "$vl last logits");
        check($greedy === array_slice($exp['argmax'], 0, count($greedy)), "$vl greedy: " . json_encode($greedy));
    });
}
