<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;

/* round 96: the device-resident decode loop (a sequence generating alone on ggml-cuda queues its steps, the token on the device) in fibers with a
 * waiter: sequence A alone in a fiber, B arriving after A's 10th token and done before A: both get the tokens they get alone (greedy, and sampled
 * by the device with a seed); A leaves the device loop while B runs (their steps coalesce) and goes back to it when alone again (deviceSteps);
 * and a seed gives the same sampled tokens through the device loop and step by step (SKEIN_NO_PIPELINE): the random number is the position's */
t('generator: the device loop in fibers, a second sequence joining and leaving; device sampling by seed (QWEN35_DIR, ggml-cuda)', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/config.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($x) => str_starts_with($x, 'ggml-cuda')));
    if (!$devs) { echo "     (skipped: no ggml-cuda device)\n"; return; }
    ini_set('memory_limit', '-1');
    $m = Skein\models\load($d, DType::Float16, slots: 2);
    $tok = Skein\tokenizers\load($d);
    $pa = $tok->encode("<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n");
    $pb = $tok->encode("<|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\n");
    $g = new Skein\models\Generator($m, 160, ['backend' => 'ggml', 'device' => $devs[0]]);
    foreach ([[], ['temperature' => 0.9, 'top_p' => 0.95, 'min_p' => 0.02, 'seed' => 7]] as $sampling) {
        $what = $sampling ? 'sampled' : 'greedy';
        $aloneA = iterator_to_array($g->generate($pa, 40, $sampling), false);
        $aloneB = iterator_to_array($g->generate($pb, 12, $sampling + ($sampling ? ['seed' => 8] : [])), false);
        putenv('SKEIN_NO_PIPELINE=1');
        $stepA = iterator_to_array($g->generate($pa, 40, $sampling), false);
        putenv('SKEIN_NO_PIPELINE');
        check($stepA === $aloneA, "$what: the device loop's tokens are the step-by-step loop's");
        Skein\setup_async(fn($s) => Fiber::suspend($s));
        $got = ['a' => [], 'b' => []];
        $fa = new Fiber(function () use ($g, $pa, $sampling, &$got) { foreach ($g->generate($pa, 40, $sampling) as $x) $got['a'][] = $x; });
        $fb = new Fiber(function () use ($g, $pb, $sampling, &$got) { foreach ($g->generate($pb, 12, $sampling + ($sampling ? ['seed' => 8] : [])) as $x) $got['b'][] = $x; });
        $fib = ['a' => $fa]; $streams = ['a' => $fa->start()];
        $mark = [];
        while ($fib) {
            if (!isset($mark['join']) && count($got['a']) >= 10) { $mark['join'] = $g->deviceSteps; $fib['b'] = $fb; $streams['b'] = $fb->start(); }
            if (isset($mark['join']) && !isset($mark['left']) && $fb->isTerminated()) $mark['left'] = $g->deviceSteps;
            $r = array_filter($streams); $w = $e = null;
            if ($r && !stream_select($r, $w, $e, 300)) throw new RuntimeException('timeout');
            foreach ($r as $k => $_) { $s = $fib[$k]->resume(); if ($fib[$k]->isTerminated()) unset($fib[$k], $streams[$k]); else $streams[$k] = $s; }
            if (!$r) foreach ($fib as $k => $f) if ($f->isTerminated()) unset($fib[$k], $streams[$k]);
        }
        Skein\reset_async();
        $mark['left'] ??= $g->deviceSteps;
        check($got['a'] === $aloneA, "$what: A's tokens with B joining and leaving are its tokens alone");
        check($got['b'] === $aloneB, "$what: B's tokens beside A are its tokens alone");
        check($mark['left'] - $mark['join'] <= 2, "$what: A left the device loop while B ran (" . ($mark['left'] - $mark['join']) . ' steps queued meanwhile)');
        check($g->deviceSteps - $mark['left'] >= 10, "$what: A went back to the device loop when alone (" . ($g->deviceSteps - $mark['left']) . ' steps queued after B)');
    }
});

/* round 96 (gate failure: every 27B Q4_K_M row of gen-gates missing): a table kept on the host (a lookup front: a block-quantised table, or one under
 * SK_MAPPED_LOOKUP_MIN_BYTES, as qwen3_5-tiny's) is read by the token id there, and the device loop read each queued step's token back: in a fiber
 * it never waited, ran its whole generation before the next fiber started, and start() gave the caller no stream (stream_select(): "not a valid
 * stream resource"). In a fiber such a sequence takes the step-by-step loop (it waits, the others run); outside a fiber it keeps the device loop */
t('generator: a host lookup table in a fiber: the sequence waits and others run (qwen3_5-tiny, ggml-cuda)', function () {
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($x) => str_starts_with($x, 'ggml-cuda')));
    if (!$devs) { echo "     (skipped: no ggml-cuda device)\n"; return; }
    $p = new Skein\Project();
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', DType::Float32, project: $p, slots: 2);
    $g = new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $devs[0]]);
    $pa = [1, 2, 3, 4, 5]; $pb = [9, 8, 7];
    $aloneA = iterator_to_array($g->generate($pa, 16), false);
    $aloneB = iterator_to_array($g->generate($pb, 8), false);
    $front = false;
    // (compiler 4, item 1+4: with the flat batch its plans are the ones that run; the step graph's never do)
    foreach ($p->stats((fn() => $this->flatGraph() ?? $this->graph)->call($g))['plans'] as $pl) foreach ($pl['lookups'] ?? [] as $lk) $front = $front || $lk['where'] === 'host';
    check($front, 'the step plans keep the table on the host (the case this tests)');
    check($g->deviceSteps > 0, 'outside a fiber: the device loop (' . $g->deviceSteps . ' steps queued)');
    Skein\setup_async(fn($s) => Fiber::suspend($s));
    try {
        $got = ['a' => [], 'b' => []]; $order = '';
        $fa = new Fiber(function () use ($g, $pa, &$got, &$order) { foreach ($g->generate($pa, 16) as $x) { $got['a'][] = $x; $order .= 'a'; } });
        $fb = new Fiber(function () use ($g, $pb, &$got, &$order) { foreach ($g->generate($pb, 8) as $x) { $got['b'][] = $x; $order .= 'b'; } });
        $fib = ['a' => $fa]; $streams = ['a' => $fa->start()];   // (B starts once A decodes alone: A's 3rd token)
        check(is_resource($streams['a']), 'A waits in its fiber (start() gave a stream)');
        while ($fib) {
            if (!isset($fib['b']) && !$fb->isStarted() && count($got['a']) >= 3) { $fib['b'] = $fb; $streams['b'] = $fb->start(); }
            $r = array_filter($streams, 'is_resource'); $w = $e = null;
            if ($r && !stream_select($r, $w, $e, 300)) throw new RuntimeException('timeout');
            foreach ($r as $k => $_) { $s = $fib[$k]->resume(); if ($fib[$k]->isTerminated()) unset($fib[$k], $streams[$k]); else $streams[$k] = $s; }
            foreach ($fib as $k => $f) if ($f->isTerminated()) unset($fib[$k], $streams[$k]);
        }
    } finally {
        Skein\reset_async();
    }
    check($got['a'] === $aloneA && $got['b'] === $aloneB, "the tokens are each one's alone");
    check(str_contains($order, 'b') && strpos($order, 'b') < strrpos($order, 'a'), "B started after A's 3rd token, and its tokens came before A was done ($order)");
});

/* ternary round 10: the device loop (one sequence alone) and generateBatch() run each step as a prepared call (Project::prepare(), Skein\Call),
 * made once per pair of token tensors (the host token, the two device tokens) and run again with the position written in place: a generation's
 * prepared calls do not grow with its length, and the tokens are the step-by-step loop's. (Before, every queued step was a computeInto(): no
 * prepared call at all in the device loop.) */
t('generator: the device loop and generateBatch() reuse their prepared calls (qwen3_5-tiny, ggml-cuda)', function () {
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($x) => str_starts_with($x, 'ggml-cuda')));
    if (!$devs) { echo "     (skipped: no ggml-cuda device)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', DType::Float32, slots: 3);
    $g = new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $devs[0]]);
    $pa = [1, 2, 3, 4, 5];
    putenv('SKEIN_NO_PIPELINE=1');
    $step = iterator_to_array($g->generate($pa, 24), false);
    putenv('SKEIN_NO_PIPELINE');
    foreach ([8, 24] as $n) {
        [$p0, $d0] = [$g->prepared, $g->deviceSteps];
        $got = iterator_to_array($g->generate($pa, $n), false);
        check($got === array_slice($step, 0, $n), "$n tokens: the device loop's are the step-by-step loop's");
        check($g->deviceSteps - $d0 >= $n - 2, "$n tokens: the device loop ran (" . ($g->deviceSteps - $d0) . ' steps queued)');
        check($g->prepared - $p0 >= 3 && $g->prepared - $p0 <= 4, "$n tokens: 3 prepared calls for the queued steps (and one for the first token), not one a step (" . ($g->prepared - $p0) . ')');
    }
    $prompts = [[1, 5, 9, 3], [2, 7, 4], [6, 11, 9]];   // (no prompt of 2 tokens: its first token alone is a prepared call of runInSlot())
    $want = [];
    foreach ($prompts as $k => $p) $want[$k] = iterator_to_array($g->generate($p, 10), false);
    $p0 = $g->prepared;
    $got = [];
    foreach ($g->generateBatch($prompts, 10) as $toks) foreach ($toks as $k => $t) $got[$k][] = $t;
    ksort($got);
    check($got === $want, 'generateBatch(): the tokens of generate() (' . json_encode($got) . ')');
    check($g->prepared - $p0 === 3, 'generateBatch(): 3 prepared calls for one composition of 10 steps (' . ($g->prepared - $p0) . ')');
});
