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
        Skein\set_waiter(fn($s) => Fiber::suspend($s));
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
        Skein\set_waiter(null);
        $mark['left'] ??= $g->deviceSteps;
        check($got['a'] === $aloneA, "$what: A's tokens with B joining and leaving are its tokens alone");
        check($got['b'] === $aloneB, "$what: B's tokens beside A are its tokens alone");
        check($mark['left'] - $mark['join'] <= 2, "$what: A left the device loop while B ran (" . ($mark['left'] - $mark['join']) . ' steps queued meanwhile)');
        check($g->deviceSteps - $mark['left'] >= 10, "$what: A went back to the device loop when alone (" . ($g->deviceSteps - $mark['left']) . ' steps queued after B)');
    }
});
