<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;

/* ternary round 12 (issue #7): a slot pool's default max_batch_tokens is measured once its first prompt piece has run (the backend's plans: their
 * values' memory, the weights held), within what the project allows on the device (Project::setBudget()). The estimate before it overstated the
 * weights of a quantised model and understated a token's values: Qwen3.8-27B AWQ at 16 slots got 64 tokens a run, its prompts in pieces of 64.
 * Here the tiny model under a 4 MB budget on ggml-cpu: the estimate (its own per-token rule, the budget for the device's memory) is above what
 * the measured values allow; after the first prompt the measured one is the cap and the chunk, and the tokens are those without a budget */
t('generator: the default max_batch_tokens measured after the first prompt piece, within the project\'s budget (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $run = function (string $budget) {
        $p = new Skein\Project(['ggml-cpu:0'], backend: 'ggml');
        $p->setBudget('ggml-cpu:0', $budget);
        $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: $p, slots: 2);
        $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
        $before = $g->maxBatchTokens;
        $tokens = iterator_to_array($g->generate(range(5, 104), 3), false);
        return [$before, $g->maxBatchTokens, $g->chunk, $tokens];
    };
    [$b1, $a1, , $t1] = $run('1G');
    [$b4, $a4, $c4, $t4] = $run('4M');
    check($b1 === 512 && $b4 <= $b1, "the estimate within the budget, at most the chunk asked: $b1 at 1 GB, $b4 at 4 MB");
    check($a4 >= 64 && $a4 < 512, "measured after the first prompt: $a4 tokens a run (the estimate $b4)");
    check($c4 === min(256, $a4), "the prompt's chunk follows it: $c4");
    check($a4 % 64 === 0, "the measured tokens a run are a multiple of 64 (a piece of the bounded set): $a4");
    check($a1 === 512, "with room: the chunk asked, 512 ($a1; a pass of several prompts' chunks takes memory the plan's values do not count)");
    check($t4 === $t1, 'the same tokens');
});

/* ternary round 12 (issue #7): a prompt runs in pieces of a bounded set of sizes (a chunk, multiples of 64, the rest under 64), each a plan
 * compiled once: a server's prompts of almost every length made a plan each (the 27B: 168 plans for 200 requests at 16 sequences). Here 32
 * lengths (64 k + 5 and 64 k + 17, k 1..16, up to 1041 tokens; the chunk 512): their pieces are of 10 sizes; and a prompt's tokens are the
 * same as when its pieces are the whole prompt at once (a slot pool with a chunk past its length) */
t('generator: prompts of 32 lengths run in pieces of 10 sizes, a plan each (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 1);
    $g = new Skein\models\Generator($m, 1100, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    iterator_to_array($g->generate([7, 8, 9], 2), false);   // (the decode step's plan)
    $before = count($g->stats()['plans']);
    $first = [];
    foreach ([5, 17] as $r) for ($k = 1; $k <= 16; $k++) $first[64 * $k + $r] = iterator_to_array($g->generate(array_map(fn($i) => 5 + ($i * 7) % 90, range(1, 64 * $k + $r)), 1), false)[0];
    $made = count($g->stats()['plans']) - $before;
    check($made <= 10, "32 prompt lengths, $made plans made (at most 10 sizes of pieces)");
    $whole = new Skein\models\Generator($m, 1100, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 1100]);
    $same = 0;
    foreach ([69, 645, 1041] as $n) $same += $whole->generate(array_map(fn($i) => 5 + ($i * 7) % 90, range(1, $n)), 1)->current() === $first[$n];
    check($same === 3, "the first tokens of 69, 645 and 1041 tokens are those of the prompt in one run ($same of 3)");
});

/* (issue #7) the measured max_batch_tokens leaves out the part of a plan's temporaries that does not grow with the tokens (ggml-cuda: 128 MiB of
 * workspaces, a weight's copy). Counted per token over the 64 tokens of the first prompt piece it made 2 MiB a token: Qwen3.8-27B at 16 slots got 222
 * tokens a run (its prompts in pieces of 222: 441 tokens a second against 698 with 512). Here the tiny model under a 1 GB budget on ggml-cuda: the
 * room is a few hundred MB, the tokens' own values are kilobytes */
t('generator: the measured max_batch_tokens does not scale a plan\'s fixed temporaries per token (ggml-cuda)', function () {
    $dev = null;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (str_starts_with($d, 'ggml-cuda')) { $dev = $d; break; }
    if ($dev === null) { echo "     (skipped: no ggml-cuda)\n"; return; }
    $p = new Skein\Project([$dev], backend: 'ggml');
    $p->setBudget($dev, '1G');
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: $p, slots: 2);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => $dev]);
    $tokens = iterator_to_array($g->generate(range(5, 104), 3), false);
    check($g->maxBatchTokens === 512, "measured after the first prompt: {$g->maxBatchTokens} tokens a run (512 asked)");
    check(count($tokens) === 3, 'tokens');
});

/* (issue #7) a prompt's piece while sequences decode is sized by the measured pass times: the largest size (64, 128, 256 ...) whose pass is within
 * the pause target, at least 64; a size not measured yet is run once, the smallest first. A fixed table of pass times stands for the batcher's stats */
t('generator: the prompt piece while others decode is the largest whose measured pass is within the pause target', function () {
    $f = Skein\models\Generator::pieceForPause(...);
    $pass = [1 => 25.0, 64 => 107.0, 128 => 143.0, 256 => 191.0, 512 => 354.0];   // (Qwen3.8-27B AWQ on a 3090)
    check($f($pass, 512, 200.0) === 256, '200 ms: 256 (' . $f($pass, 512, 200.0) . ')');
    check($f($pass, 512, 150.0) === 128, '150 ms: 128');
    check($f($pass, 512, 400.0) === 512, '400 ms: 512');
    check($f($pass, 512, 50.0) === 64, 'under every pass: the smallest piece, 64');
    check($f($pass, 320, 400.0) === 256, 'a chunk of 320: 256, the largest size up to it');
    check($f($pass, 512, 0.0) === 512, 'no target: the chunk');
    check($f($pass, 64, 10.0) === 64 && $f($pass, 40, 10.0) === 40, 'a chunk of 64 or less: the chunk');
    check($f([], 512, 200.0) === 64, 'nothing measured: 64 first');
    check($f([64 => 107.0], 512, 200.0) === 128, '64 measured within the target: 128 is run once');
    check($f([64 => 107.0, 128 => 300.0], 512, 200.0) === 64, '128 measured over the target: 64, 256 is not tried');
    check($f($pass, 512, 200.0) === $f($pass + [32 => 5.0, 1024 => 1.0], 512, 200.0), 'other sizes of the table do not matter');
});
