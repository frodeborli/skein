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

t('round 93: the recurrent states of slot pools in Float16 (Qwen3_5::withStateDtype(), read into Float32, advanced in Float32, stored rounded): the step graph on every ggml device in place gives the reference backend\'s tokens over the same Float16 states; the Generator holds them in Float16 for slot pools on ggml-cuda, in Float32 under numerics \'exact\', with gdn_state \'f32\', and without slots', function () {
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
    $cuda = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')));
    if (!$cuda) { echo "     (the Generator's choice: skipped, no ggml-cuda device)\n"; return; }
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $dt = fn($m, $o = []) => (new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $cuda[0]] + $o))->model->stateDtype()->name;
    check($dt(mload($dir, 'ggml', slots: 2)) === 'Float16', 'slots on ggml-cuda: Float16');
    check($dt(mload($dir, 'ggml', slots: 2)->withNumerics('exact')) === 'Float32', "numerics 'exact': Float32");
    check($dt(mload($dir, 'ggml', slots: 2), ['gdn_state' => 'f32']) === 'Float32', "gdn_state 'f32': Float32");
    check($dt(mload($dir, 'ggml')) === 'Float32', 'no slots: Float32');
    $threw = false;
    try { $dt(mload($dir, 'ggml', slots: 2), ['gdn_state' => 'bf16']); } catch (\ValueError) { $threw = true; }
    check($threw, "gdn_state 'bf16': a ValueError");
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
    foreach ([[null, []], [2, []], [null, ['attention_length' => 'full']]] as [$slots, $o]) {
        $g = new Skein\models\Generator(mload($dir, 'ggml', slots: $slots), 600, ['backend' => 'ggml'] + $o);
        check(iterator_to_array($g->generate($prompt, 270), false) === $want, 'the reference\'s tokens, slots ' . var_export($slots, true) . ' ' . json_encode($o));
    }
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
    $g = new Skein\models\Generator(mload($dir, $backend, slots: 3, settings: ['prefer' => 'speed']), 32, ['backend' => $backend]);
    $first = new ArrayObject();
    [$res] = run_fibers(array_map(fn($k) => function () use ($g, $prompts, $k, $first) {
        $out = [];
        foreach ($g->generate($prompts[$k], 6) as $t) { if (!$out) $first[] = $k; $out[] = $t; }
        return $out;
    }, range(0, 6)));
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
    check($g->admitted === 7, 'every sequence took a slot');
    $st = $g->stats()['batching'];
    if ($backend === 'ggml') check($st['enabled'] && $st['coalesced_calls'] > $st['coalesced_runs'], 'coalesced: ' . json_encode($st));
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

t('round 67: a language model\'s token embedding, a table the step graph only looks rows up in (an untied model: qwen3_5-tiny), stays in host memory on every GPU device and on pjrt: the same tokens as with the table on the device (the option lookup_tables: "device"), prefill in chunks and one token at a time, a slot pool too; the device holds the table\'s bytes less, explain() says where it is and how often it is read. A tied model (llama-tiny: the table is also the output\'s product) is as before: the table stays on the device, explain() says why', function () {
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
            foreach (['host' => [], 'device' => ['lookup_tables' => 'device']] as $mode => $extra) {
                foreach ([null, 2] as $slots) {
                    $proj = new Skein\Project();
                    $m = load(__DIR__ . "/data/$name", project: $proj, slots: $slots, settings: ['matmulPrecision' => 'high']);
                    $g = new Skein\models\Generator($m, 32, $extra + ['backend' => $backend, 'prefillChunk' => 2] + ($dev ? ['device' => $dev] : []));
                    $runs[$mode][] = iterator_to_array($g->generate([5, 17, 3, 9, 1], 8), false);
                    if ($slots === null) {
                        $runs[$mode][] = [$g->step(7), $g->step(11)];
                        $mem[$mode] = array_sum(array_map(fn($g) => array_sum(array_column($g['memory'], 'weights')), $proj->memory()['graphs']));
                        $ex[$mode] = $proj->explain();
                    }
                }
            }
            check($runs['host'] === $runs['device'], "$name on $at: the tokens " . json_encode($runs['host']) . ' with the table in host memory, ' . json_encode($runs['device']) . ' on the device');
            $bytes = 128 * 64 * 4;
            if ($tied) {
                check(!str_contains($ex['host'], 'only looked up in'), "$name on $at: tied, no table in host memory\n" . $ex['host']);
                check(str_contains($ex['host'], "(128 x 64 Float32, 32.0 KB) is on") && str_contains($ex['host'], 'with the work: the graph also reads it in a'), "$name on $at: explain() says why the tied table stays\n" . $ex['host']);
                if ($mem['device'] > 0) check($mem['device'] === $mem['host'], "$name on $at: tied, the same weights on the device ({$mem['host']}, {$mem['device']})");
            } else {
                // (round 96) a device that reads host memory mapped (ggml-cuda) takes the rows where they are: no lookup on the host, so no rate
                check(preg_match('/A table only looked up in \(128 x 64 Float32, 32\.0 KB\) stays in host memory(.*Measured over (\d+) runs: ([\d.]+) rows|: \S+ reads the rows each run takes where they are \(the table mapped for the device)/', $ex['host']) === 1, "$name on $at: explain() names the table in host memory, and its rate or that the device reads it mapped\n" . $ex['host']);
                check(str_contains($ex['device'], '(128 x 64 Float32, 32.0 KB) is on') && str_contains($ex['device'], 'the option lookup_tables: "device" keeps it there'), "$name on $at: lookup_tables: \"device\" in explain()\n" . $ex['device']);
                if ($mem['device'] > 0) check($mem['device'] - $mem['host'] === $bytes, "$name on $at: the device holds the table's $bytes bytes less: " . ($mem['device'] - $mem['host']));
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
