<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;

/* (cleanup 5; ternary round 12, issue #7) a slot pool's default max_batch_tokens is the placement's, when the Generator is made: per device the room
 * the placement gives less the weights, the activations and the pools, over a token's activations (Generator::sizing()). A budget bounds the pools
 * (what stays), not a run's tokens (memory limits are guidance: their activations are given back after the run). It was an estimate of its own (the
 * budget for the device's memory, 4 x (8 hidden + 4 intermediate) bytes a token) measured again after the first prompt piece. Here the tiny model
 * under budgets of 1 GB and 4 MB on ggml-cpu: the same tokens a run under both, the figure does not change when a prompt has run, the prompt's
 * chunk follows it (compiler round 4, item 0: Qwen3.5 has a padded form, its chunk asked is 1,024, at most max_batch_tokens and maxLen), and the
 * tokens are the same */
t('generator: the default max_batch_tokens is the placement\'s from the start; a budget bounds the pools, not a run\'s tokens (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $run = function (string $budget) {
        $p = new Skein\Project(['ggml-cpu:0'], backend: 'ggml');
        $p->setBudget('ggml-cpu:0', $budget);
        $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: $p, slots: 2);
        $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
        $before = $g->maxBatchTokens;
        $tokens = iterator_to_array($g->generate(range(5, 104), 3), false);
        return [$before, $g->maxBatchTokens, $g->chunk, $tokens, $g->memory()['sizing']];
    };
    [$b1, $a1, , $t1] = $run('1G');
    [$b4, $a4, $c4, $t4, $z4] = $run('4M');
    check($b4 > 64 && $b4 === $b1, "the same tokens a run under both budgets, above the floor: $b4 at 4 MB, $b1 at 1 GB");
    check($a1 === $b1 && $a4 === $b4, "the same after a prompt ran: $a1, $a4");
    check($c4 === min(1024, 256, $a4), "the prompt's chunk follows it: $c4 (1,024 asked, maxLen 256)");
    check(($z4['max_batch_tokens'] ?? null) === $b4 && ($z4['room'] ?? 0) > 0 && ($z4['token_bytes'] ?? 0) > 0, 'memory() says the sizing: ' . json_encode($z4));
    check($t4 === $t1, 'the same tokens');
});

/* (cleanup 5 fix) the sizing's probe is the step graph as it runs: placed where the step graph is. It was placed over the device, the host and
 * the reference backend, a list of its own: with device speeds that made a one-token run cheaper on reference:cpu (a ggml-cpu run cost learned
 * under load, 6.7 ms), the one-token probe of qwen3_5-tiny ran there, the device had no figures and max_batch_tokens fell to its floor of 64 for
 * every model (the 35B on the 3090 too: 64-token prefill passes, half the speed) */
t('generator: the sizing is that of the step graph\'s own placement, above the floor (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 2);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $z = $g->memory()['sizing'];
    $where = (fn() => array_values(array_unique(array_map(fn($st) => $st['target'], array_filter($this->project->placement($this->graph, $this->slotPlanInputs($this->slots))['stages'], fn($st) => empty($st['host_in_place']))))))->call($g);
    check(array_keys($z['devices']) === ['ggml:ggml-cpu:0'] && $where === ['ggml:ggml-cpu:0'], 'the probe and the step graph on ggml-cpu: ' . json_encode(array_keys($z['devices'])) . ', ' . json_encode($where));
    check($z['max_batch_tokens'] > 64 && $g->maxBatchTokens === $z['max_batch_tokens'], "above the floor: {$z['max_batch_tokens']}");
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

/* (issue #7, cleanup 5) what the card holds for ggml beside the plans (its fixed part, the CUDA context, and its temporaries: pools, cuBLAS's workspaces)
 * comes out of the room once, not per token: counted per token over the first prompt piece, the 27B at 16 slots got 222 tokens a run (its prompts in
 * pieces of 222: 441 tokens a second against 698 with 512). Here the tiny model under a 1 GB budget on ggml-cuda: the room is a few hundred MB, the
 * tokens' own values are kilobytes: at least the chunk asked, the same after a prompt */
t('generator: the default max_batch_tokens counts the card\'s fixed part and temporaries once, not per token (ggml-cuda)', function () {
    $dev = null;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (str_starts_with($d, 'ggml-cuda')) { $dev = $d; break; }
    if ($dev === null) { echo "     (skipped: no ggml-cuda)\n"; return; }
    $p = new Skein\Project([$dev], backend: 'ggml');
    $p->setBudget($dev, '1G');
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: $p, slots: 2);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => $dev]);
    $before = $g->maxBatchTokens;
    $tokens = iterator_to_array($g->generate(range(5, 104), 3), false);
    check($before >= 1024 && $g->maxBatchTokens === $before, "{$before} tokens a run (at least the 1,024 a model with a padded form asks), the same after the first prompt ({$g->maxBatchTokens})");
    check($g->chunk === min(1024, 256), "the chunk: {$g->chunk} (1,024 asked, maxLen 256)");
    check(count($tokens) === 3, 'tokens');
});

/* (cleanup) the sizing sizes a run's tokens by what the card has free now, not by its memory: the placement report it reads plans against the device's
 * memory (deterministic reports), and Qwen4-35B-A3B on the 3090, beside 2 GB other processes held, was given a chunk of 1,024 whose compile at
 * load (the padded piece) found no memory for the weights; and the token probe is the padded piece's (batch = slots: its activations grew per
 * slot x token, the one-row step graph's per token). Here the tiny model in 4-slot pools on a card held full (as the driver says it, less its
 * weights, its pools and 300 tokens of a run): it is made, its tokens a run are at most those 300, and a prompt longer than the chunk runs */
t('generator: a card held full but for the weights, the pools and a few hundred tokens: the chunk compiled at load fits (ggml-cuda)', function () {
    $dev = null;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (str_starts_with($d, 'ggml-cuda')) { $dev = $d; break; }
    if ($dev === null) { echo "     (skipped: no ggml-cuda)\n"; return; }
    ini_set('memory_limit', '-1');
    $mk = fn() => new Skein\models\Generator(Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 4), 2048, ['backend' => 'ggml', 'device' => $dev, 'prewarm' => false]);
    $free = function () use ($dev): int {   // (what the driver has free on the card now: Skein\devices()' free_memory is the figure when the backend found it)
        $id = array_values(array_filter(Skein\devices(), fn($x) => $x['backend'] === 'ggml' && $x['name'] === $dev))[0]['physical_id'];
        foreach (explode("\n", (string)shell_exec('nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null')) as $l)
            if (str_contains($l, ',') && str_replace('-', '', substr(trim(explode(',', $l)[0]), 4)) === $id) return (int)trim(explode(',', $l)[1]) << 20;
        return -1;
    };
    if ($free() < 0) { echo "     (skipped: no nvidia-smi to say what is free on the card)\n"; return; }
    // (its slot and token bytes, and its weights: what the card is left for; run once, as a server has run: what ggml makes on the card at its
    // first products, cuBLAS's handle and workspace, is made then and measured, and a card held full before it aborts the process in cublasCreate)
    $g0 = $mk();
    foreach ($g0->generate(range(5, 70), 2) as $_) {}
    $z = $g0->memory()['sizing'];
    unset($g0);
    gc_collect_cycles();
    $k = 300;
    $want = $free() - array_sum(array_column($z['devices'], 'weights')) - 4 * $z['slot_bytes'] - $k * $z['token_bytes'];
    $card = new Skein\ggml\Device($dev);
    $blk = Buffers\Buffer::fromString(str_repeat("\0", 1 << 26))->view(DType::Float32, [1 << 24]);   // (64 MiB)
    $held = [];
    // (up to that much: another process on the card may take some meanwhile; the tokens left are counted from what is free after the hold)
    for ($h = 0; $h + (1 << 26) <= $want; $h += 1 << 26) { try { $held[] = $blk->to($card); } catch (\RuntimeException $e) { break; } }
    $left = intdiv(max(0, $free() - array_sum(array_column($z['devices'], 'weights')) - 4 * $z['slot_bytes']), $z['token_bytes']);
    try {
        $g = $mk();
    } catch (\Throwable $e) { check(false, 'made: ' . get_class($e) . ': ' . substr($e->getMessage(), 0, 300)); return; }
    check($left < 2048, "the card is held (room for $left tokens left)");
    check($g->maxBatchTokens <= max(64, $left) && $g->chunk <= $g->maxBatchTokens, "made: {$g->maxBatchTokens} tokens a run, chunk {$g->chunk} (room for $left tokens left)");
    $out = iterator_to_array($g->generate(array_map(fn($i) => 5 + ($i * 7) % 90, range(1, 700)), 2), false);
    check(count($out) === 2, 'a prompt of 700 tokens runs');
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

/* (issue #7, regression) the pause target is off by default: 300 ms made the pieces of a prompt small while others decoded, and on Qwen3.8-27B AWQ at
 * 16 requests cost 28% of the tokens a second against no target (91.7 -> 66.0 tok/s; 0: 83.8, 1000: 92.8). The option stays */
t('generator: no pause target by default (pauseMs 0: a prompt runs in chunks while others decode); the option sets one (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 2);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $s = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'pauseMs' => 150]);
    check($g->pauseMs === 0.0, "default: no target ({$g->pauseMs})");
    check(Skein\models\Generator::pieceForPause([64 => 107.0, 128 => 143.0], 128, $g->pauseMs) === 128, 'and so the piece is the chunk');
    check($s->pauseMs === 150.0, "pauseMs => 150: {$s->pauseMs}");
});

/* (issue #7) prewarm(): the plans of a prompt's pieces prepared ahead. The tiny model on ggml-cpu, 2 slots, a chunk of 128.
 * (compiler round 4, item 0) Qwen3.5 has a padded form (CausalLM::padded()): the chunk's piece is compiled when the Generator is made, and
 * 64, 32, 16, 8, 4 and 2 (the decode step's single token is not a piece): 6 plans, 7 sizes in all. (compiler 4, item ii) Those 6 are queued on
 * libskein's compile thread when the Generator is made; prewarm() waits for them and returns those that landed. (No size is run alone twice next
 * to a larger one measured: nothing is pruned, and no list is saved) */
$prewarmLoop = function (array $fibers) {   // (a plain scheduler: a fiber waits by suspending with its stream; started in the given order)
    $fib = $streams = [];
    foreach ($fibers as $k => $f) { $fib[$k] = $f; $streams[$k] = $f->start(); if ($f->isTerminated()) unset($fib[$k], $streams[$k]); }
    while ($fib) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 60)) throw new RuntimeException('timeout');
        foreach ($r as $k => $_) { $s = $fib[$k]->resume(); if ($fib[$k]->isTerminated()) unset($fib[$k], $streams[$k]); else $streams[$k] = $s; }
    }
};
$prewarmGen = function (array $opts = []) {
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 2, settings: ['maxBatchTokens' => 128]);
    return new Skein\models\Generator($m, 400, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 128] + $opts);
};
t('generator: prewarm() prepares the plans of the pieces; a prompt of a new length then makes none, with the tokens it has without (ggml-cpu)', function () use ($prewarmLoop, $prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $prompt = fn($n) => array_map(fn($i) => 5 + ($i * 7) % 90, range(1, $n));
    $cold = $prewarmGen();
    $want = [];
    foreach ([77, 150, 301] as $n) $want[$n] = iterator_to_array($cold->generate($prompt($n), 4), false);
    $g = $prewarmGen();
    Skein\setup_async(fn($s) => Fiber::suspend($s));
    $made = 0;
    check($g->stats()['pieces']['sizes'] === [128] && $g->stats()['pieces']['queued'] === [64, 32, 16, 8, 4, 2], 'the chunk\'s piece compiled when the Generator is made, the others queued: ' . json_encode($g->stats()['pieces']));
    $prewarmLoop([new Fiber(function () use ($g, &$made) { $made = $g->prewarm(); })]);
    $plans = count($g->stats()['pieces']['plans']);
    $sizes = $g->stats()['pieces']['sizes'];
    $got = [];
    $prewarmLoop([new Fiber(function () use ($g, $prompt, &$got) { foreach ([77, 150, 301] as $n) $got[$n] = iterator_to_array($g->generate($prompt($n), 4), false); })]);
    Skein\reset_async();
    check($made === $g->prewarmPlans && $made === 6 && $sizes === [128, 64, 32, 16, 8, 4, 2] && $plans === 7, "prewarm() prepared $made plans (64 down to 2): sizes " . json_encode($sizes) . ", $plans plans");
    check(count($g->stats()['pieces']['plans']) === $plans, 'prompts of 77, 150 and 301 tokens made no plan of a piece: ' . (count($g->stats()['pieces']['plans']) - $plans));
    check($got === $want, 'the tokens are those of a Generator that did not prewarm (its pieces all padded to 128)');
    check($g->prewarm() === 0, 'prewarm() is done once');
});

/* (compiler round 4, item 0 fix) a padded piece is one sequence's tokens: the values its plan is placed with (placement(), what the fit is decided on)
 * grow with the slots by no more than the pools themselves (their views), whatever the chunk. Before, the piece graph's batch was bounded by the
 * slots, and placement sized each value at its dimensions' maximum, slots x tokens: 88 MB at a chunk of 256 with 16 slots against 5.3 MB with 1 */
t('generator: a padded piece plans its values for one sequence, whatever the slots (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $f = [];
    foreach ([64, 256] as $chunk) foreach ([1, 16] as $slots) {
        $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: $slots);
        $g = new Skein\models\Generator($m, 400, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => $chunk, 'prewarm' => false]);
        $f[$chunk][$slots] = (function () use ($chunk) {
            $seq = (object)['position' => 0, 'slotT' => self::scalar(0), 'posT' => self::scalar(0), 'nextT' => self::scalar(0)];
            $st = $this->project->placement($this->paddedGraph(), $this->pieceInputs($seq, [0], $chunk))['stages'];
            return ['values' => array_sum(array_map(fn($s) => (int)($s['activations'] ?? 0), $st)), 'pools' => array_sum(array_map(fn($s) => (int)($s['state'] ?? 0), $st))];
        })->call($g);
    }
    foreach ([64, 256] as $c) {
        [$one, $many] = [$f[$c][1], $f[$c][16]];
        check($one['values'] > 0 && $many['pools'] > $one['pools'] && $many['values'] - $one['values'] <= $many['pools'] - $one['pools'],
            sprintf('chunk %d: values %.2f MB with 1 slot, %.2f MB with 16; the pools %.2f MB and %.2f MB', $c, $one['values'] / 2**20, $many['values'] / 2**20, $one['pools'] / 2**20, $many['pools'] / 2**20));
    }
});

/* (issue #31) a server keeps each model's cache in its own directory by setting SKEIN_STD_CACHE_DIR around the load and the Generator: the
 * list of piece sizes pruned later (during a request, the variable unset or another model's) is written where the Generator read it, and so are
 * the weights' derived bytes of a graph made after the load. Before, both asked the environment at each use: the pruned list went to the other
 * directory, the next load did not find it */
t('generator: the cache directory of the load is kept for what is written later (pruned piece sizes, derived weights) (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $was = getenv('SKEIN_STD_CACHE_DIR');
    $base = sys_get_temp_dir() . '/skein-issue31-' . getmypid();
    [$a, $b] = ["$base/a", "$base/b"];
    $files = function (string $d) { return is_dir($d) ? array_values(array_filter(iterator_to_array(new RecursiveIteratorIterator(new RecursiveDirectoryIterator($d, FilesystemIterator::SKIP_DOTS))), fn($f) => $f->isFile())) : []; };
    $make = function () {
        $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 2);
        return new Skein\models\Generator($m, 400, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 128, 'prewarm' => false]);
    };
    $list = fn(Skein\models\Generator $g) => (fn() => $this->pieceList)->call($g);
    try {
        putenv("SKEIN_STD_CACHE_DIR=$a");
        $g = $make();
        $w = new Skein\safetensors\Weights(__DIR__ . '/data/qwen3_5-tiny/model.safetensors');
        putenv("SKEIN_STD_CACHE_DIR=$b");   // (the server's next model, or none)
        $full = $list($g);
        (function () { for ($i = 0; $i < 4; $i++) { $this->pieceTimed(128, 10.0); $this->pieceTimed(64, 12.0); } })->call($g);   // 64 no faster than 128: pruned
        $w->converted('lm_head.weight', Buffers\DType::Float16);   // (32 KB: kept in the cache)
        check($list($g) === [128] && count($full) > 1, 'the list pruned to [128] from ' . json_encode($full) . ': ' . json_encode($list($g)));
        check($files($b) === [], 'nothing written to the directory set after the load: ' . json_encode(array_map(fn($f) => $f->getPathname(), $files($b))));
        check(count(array_filter($files($a), fn($f) => str_contains($f->getPathname(), '/pieces/'))) === 1, 'the pruned list is in the load\'s directory');
        putenv("SKEIN_STD_CACHE_DIR=$a");
        check($list($make()) === [128], 'a Generator made again with that directory reads the pruned list: ' . json_encode($list($make())));
    } finally {
        $was === false ? putenv('SKEIN_STD_CACHE_DIR') : putenv("SKEIN_STD_CACHE_DIR=$was");
        exec('rm -rf ' . escapeshellarg($base));
    }
});

/* (compiler 4, item ii) the piece sizes compile on libskein's compile thread from when the Generator is made, with no fiber, loop or prewarm() of the
 * application's (on ef39002a they compiled only in prewarm(), on the application's loop: without it every short prompt was padded to the chunk).
 * Here no setup_async(): the sizes land while nothing else runs, and a prompt of 5 tokens then runs as a piece of 8 */
t('generator: the piece sizes compile in the background without a loop of the application\'s; a short prompt then runs on a small size (ggml-cpu)', function () use ($prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $g = $prewarmGen();
    $land = fn() => (fn() => $this->landSizes())->call($g);
    for ($t = 0; $t < 600 && $g->stats()['pieces']['queued']; $t++) { $land(); usleep(50000); }
    check($g->stats()['pieces']['queued'] === [] && $g->stats()['pieces']['sizes'] === [128, 64, 32, 16, 8, 4, 2], 'every size compiled and landed: ' . json_encode($g->stats()['pieces']));
    iterator_to_array($g->generate([5, 6, 7, 8, 9], 2), false);
    $runs = (new ReflectionProperty($g, 'pieceRuns'))->getValue($g);
    check($runs === [8 => 1], 'the prompt of 5 tokens ran as a piece of 8: ' . json_encode($runs));
});

/* (compiler 4, item ii) a request while the sizes compile is served at once (its prompt pads to the chunk or to a size landed by then); the
 * compiles go on, and its tokens are those of a Generator whose sizes were all there */
t('generator: a request while the piece sizes compile in the background is served, and the sizes land after (ggml-cpu)', function () use ($prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $prompt = array_map(fn($i) => 5 + ($i * 7) % 90, range(1, 100));
    $warm = $prewarmGen();
    $warm->prewarm();   // (outside a fiber: it waits for the sizes on this thread)
    $want = iterator_to_array($warm->generate($prompt, 6), false);
    $g = $prewarmGen();
    $got = iterator_to_array($g->generate($prompt, 6), false);
    $made = $g->prewarm();
    check($got === $want, 'the tokens are those of a Generator whose sizes were there: ' . json_encode([$got, $want]));
    check($g->stats()['pieces']['sizes'] === [128, 64, 32, 16, 8, 4, 2] && $g->stats()['pieces']['queued'] === [] && $made <= 6, 'and the sizes landed: ' . json_encode($g->stats()['pieces']) . ", $made by prewarm()");
});

t('generator: prewarm is off with the option prewarm => false (ggml-cpu)', function () use ($prewarmLoop, $prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $off = $prewarmGen(['prewarm' => false]);
    Skein\setup_async(fn($s) => Fiber::suspend($s));
    $made = [];
    $prewarmLoop([new Fiber(function () use ($off, &$made) { $made = [$off->prewarm()]; })]);
    Skein\reset_async();
    check($made === [0] && $off->prewarmPlans === 0 && !$off->stats()['plans'] && count($off->stats()['pieces']['plans']) === 1, 'no plan prepared (the chunk\'s piece only, compiled when it was made): ' . json_encode($made));
});

/* (issue #25, regression) a cancelled prewarm(): the fiber that runs it is cancelled at its wait (Fiber::throw(), as phasync::cancel() does: at the
 * wait and at every later one). prewarm() swallowed it with every other Throwable and returned as if it had ended; now it passes it on after the
 * slot is released. Six cycles, cancelled at the 1st to the 6th wait: the cancellation reaches the caller, both slots are free, and the
 * Generator is freed once its caller drops it. (compiler 4, item ii) prewarm() now waits for sizes that compile on their own: a cycle whose
 * sizes had all landed before its i-th wait ends with their count, not cancelled; every cycle that was cancelled passes it on */
t('generator: a cancelled prewarm() passes the cancellation on and holds nothing (ggml-cpu)', function () use ($prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $seen = [];
    for ($i = 1; $i <= 6; $i++) {
        $g = $prewarmGen();
        Skein\setup_async(fn($s) => Fiber::suspend($s));
        $out = null;
        $f = new Fiber(function () use ($g, &$out) { try { $out = $g->prewarm(); } catch (LogicException $e) { $out = $e->getMessage(); } });
        $s = $f->start();
        for ($n = 1; !$f->isTerminated(); $n++) {
            if ($n >= $i) { $s = $f->throw(new LogicException('cancelled')); continue; }
            $r = [$s]; $w = $e = null;
            if (!stream_select($r, $w, $e, 60)) throw new RuntimeException('timeout');
            $s = $f->resume();
        }
        Skein\reset_async();
        $free = count((new ReflectionProperty($g, 'freeSlots'))->getValue($g));
        $ref = WeakReference::create($g);
        unset($g, $f, $s);
        gc_collect_cycles();
        $seen[] = [$out, $free, $ref->get() === null];
    }
    check(count(array_filter($seen, fn($c) => ($c[0] === 'cancelled' || is_int($c[0])) && $c[1] === 2 && $c[2])) === 6 && $seen[0][0] === 'cancelled',
        'per cycle the outcome (cancelled, or the sizes it waited for), the free slots, and whether the Generator was freed (the first cycle cancelled at its first wait): ' . json_encode($seen));
});

/* (issue #7, regression) without a pause target (pauseMs 0, the default) a prompt that runs while others decode does not read the batcher's pass
 * times: turnPiece() read Project::stats(), a document of every plan, up to four times a second on the thread that runs every fiber, for a target
 * there was not (27B, 16 slots, c16, prewarm's 71 plans: 105-116 tok/s against 120 without prewarm). With a target it reads them */
t('generator: without a pause target the pass times are not read while others decode; with one they are (ggml-cpu)', function () use ($prewarmLoop, $prewarmGen) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $read = [];
    foreach (['none' => [], 'target' => ['pauseMs' => 1000]] as $k => $opts) {
        $g = $prewarmGen($opts);
        Skein\setup_async(fn($s) => Fiber::suspend($s));
        $prewarmLoop([
            new Fiber(function () use ($g) { foreach ($g->generate([5, 6, 7], 40) as $_) {} }),
            new Fiber(function () use ($g) { foreach ($g->generate(array_map(fn($i) => 5 + ($i * 7) % 90, range(1, 300)), 2) as $_) {} }),
        ]);
        Skein\reset_async();
        $read[$k] = (new ReflectionProperty($g, 'passAt'))->getValue($g) > 0;
    }
    check($read === ['none' => false, 'target' => true], 'the pass times read: ' . json_encode($read));
});

/* (compiler round 20, issue #24) a Generator's state is made where it lives: on a device as zeros written there (CausalLM::newState()'s $on), never as
 * host Buffers that are moved. Every slot's pools were in host memory at once while a model loaded: 32 slots of Qwen3.8-27B (context 10240), 26 GB,
 * killed under MemoryMax=20G. Here the tiny model with 16 slots of 16384 tokens on a GPU: the most the process held (VmHWM) grows by a fraction of
 * the pools' size, and the tokens are those of the model on ggml-cpu */
t('generator: slot pools are made on their device, not in host memory first (issue #24)', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu')))[0] ?? null;
    $hwm = fn() => (int)preg_replace('/\D/', '', explode("\n", (string)strstr((string)@file_get_contents('/proc/self/status'), 'VmHWM'))[0]) >> 10;
    if (!$gpu || !$hwm()) { echo "     (skipped: needs a ggml GPU device and /proc)\n"; return; }
    $tokens = fn($g) => iterator_to_array($g->generate([7, 8, 9, 10], 6), false);
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project([$gpu], backend: 'ggml'), slots: 32);
    $tokens(new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $gpu]));   // (the device's context and its libraries: held before the measurement)
    $before = $hwm();
    $g = new Skein\models\Generator($m, 32768, ['backend' => 'ggml', 'device' => $gpu]);
    $grew = $hwm() - $before;
    $bytes = 0;
    foreach ((new ReflectionProperty($g, 'state'))->getValue($g) as $t) $bytes += array_product($t->shape->toArray()) * $t->dtype->byteSize();
    check($bytes >= 256 << 20, sprintf('the pools are large enough to tell: %d MB', $bytes >> 20));
    check($grew < ($bytes >> 20) / 4, sprintf('host memory grew by %d MB for %d MB of pools', $grew, $bytes >> 20));
    $cpu = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 2);
    check($tokens($g) === $tokens(new Skein\models\Generator($cpu, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0'])), 'the tokens are those of the model on ggml-cpu');
});

/* (cleanup 8b) one default device: the one libskein picks for a backend (Skein\devices()' mark: a GPU, the one with the most free memory, one per
 * card, else the backend's CPU device). The Generator took the ggml plugin's first device, and the encoders and encoder()/decoder_embedder() wrote
 * 'ggml-cuda:0' in (no CUDA: "No device"; two GPUs: the first, whatever was free) */
t('generator, encoders: the default device is the one libskein marks for the backend', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml plugin)\n"; return; }
    $rows = array_values(array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml'));
    $marked = array_values(array_filter($rows, fn($d) => $d['default'] ?? false));
    check(count($marked) === 1, 'one ggml device is marked: ' . json_encode(array_column($marked, 'name')));
    $gpus = []; foreach ($rows as $d) if ($d['kind'] === 'gpu') $gpus[$d['physical_id'] ?: $d['name']] ??= $d;   // (one per card, the first found)
    $want = $gpus ? array_reduce(array_values($gpus), fn($a, $d) => $a === null || $d['free_memory'] > $a['free_memory'] ? $d : $a)['name']
        : (array_values(array_filter($rows, fn($d) => $d['kind'] === 'cpu'))[0]['name'] ?? null);
    check(($marked[0]['name'] ?? null) === $want, "the mark is the GPU with the most free memory, else the CPU device: {$want}, marked " . ($marked[0]['name'] ?? 'none'));
    check(Skein\models\default_device('ggml') === $want, 'default_device() says it');
    $g = new Skein\models\Generator(Skein\models\load(__DIR__ . '/data/qwen3_5-tiny'), 64, ['backend' => 'ggml']);
    $dev = (fn() => $this->device)->call($g);
    check(($dev->name ?? null) === $want, "the Generator's device: " . ($dev->name ?? 'none'));
    foreach ([[Skein\models\Encoder::class, '__construct'], [Skein\models\DecoderEmbedder::class, '__construct'], ['Skein\models\encoder', null], ['Skein\models\decoder_embedder', null]] as [$c, $m]) {
        $r = $m ? new ReflectionMethod($c, $m) : new ReflectionFunction($c);
        $opt = array_values(array_filter($r->getParameters(), fn($p) => $p->getName() === 'options'))[0];
        check(!isset($opt->getDefaultValue()['device']), "$c names no device of its own: " . json_encode($opt->getDefaultValue()));
    }
});

/* (cleanup 8c) the device loop (a step's token kept on the device, the next step queued behind it) is taken where the device's backend defers runs
 * (Skein\devices()' deferred_runs, the plugin's SK_DEVICE_DEFERRED_RUNS), not by the device's name (it was str_starts_with('ggml-cuda')) */
t('generator: the device loop is taken exactly where the device defers runs', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml plugin)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny');
    foreach (Skein\devices() as $d) {
        if ($d['backend'] !== 'ggml') continue;
        check(array_key_exists('deferred_runs', $d), "{$d['name']}: devices() says whether it defers runs");
        $g = new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => $d['name']]);
        $loop = (fn() => $this->devicePipelined(null))->call($g);
        check($loop === ($d['deferred_runs'] ?? null), "{$d['name']}: the device loop " . ($loop ? 'taken' : 'not taken') . ', deferred_runs ' . json_encode($d['deferred_runs'] ?? null));
        if ($d['kind'] === 'cpu') check(!$loop, "{$d['name']}: a CPU device does not defer");
    }
});

/* (cleanup 5 fix 2) a one-device Generator's sizing probe is placed on the device alone, as its step graph is; the host joins only where the device
 * cannot place it. Placed over the device and the host, the whole one-token probe went to the host wherever a run there is cheaper (black: ggml-cpu
 * 4.3 us a run against ggml-cuda's 10 us), the device had no figures and max_batch_tokens was 64. Here a child process with a device profile that
 * makes the host fast and every other device slow */
t('generator: the sizing probe of one device stays on it when the host looks faster', function () {
    $dev = null;
    foreach (Skein\devices() as $d) if ($d['backend'] === 'ggml' && $d['kind'] === 'gpu') { $dev = $d['name']; break; }
    if ($dev === null || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: needs a ggml GPU and ggml-cpu)\n"; return; }
    $dir = sys_get_temp_dir() . '/skein-sizing-' . getmypid(); @mkdir($dir);
    $fast = ['run_overhead_us' => 0.01, 'op_latency_us' => 0.01, 'bw_gbps' => 100000, 'matmul_gflops' => ['f32' => 1e7, 'f16' => 1e7, 'i8' => 1e7], 'link_gbps' => 0];
    $slow = ['run_overhead_us' => 100000, 'op_latency_us' => 1000, 'bw_gbps' => 1, 'matmul_gflops' => ['f32' => 1, 'f16' => 1, 'i8' => 1], 'link_gbps' => 1];
    $devs = [];
    foreach (Skein\devices() as $d) $devs["{$d['backend']}:{$d['name']}"] = ['kind' => $d['name'], 'label' => "{$d['backend']} {$d['name']}", 'memory_bytes' => $d['memory_bytes'], 'unified' => $d['host_accessible']]
        + ($d['backend'] === 'ggml' && $d['name'] === 'ggml-cpu:0' ? $fast : $slow);
    file_put_contents("$dir/profile.json", json_encode(['version' => 1, 'created' => '2026-12-26T00:00:00+00:00', 'mode' => 'quick', 'fingerprint' => '', 'devices' => $devs]));
    file_put_contents("$dir/child.php", '<?php require ' . var_export(dirname(__DIR__) . '/vendor/autoload.php', true) . ';
        $m = Skein\models\load(' . var_export(__DIR__ . '/data/qwen3_5-tiny', true) . ', project: new Skein\Project([' . var_export($dev, true) . '], backend: "ggml"), slots: 2);
        $g = new Skein\models\Generator($m, 256, ["backend" => "ggml", "device" => ' . var_export($dev, true) . ']);
        $z = $g->memory()["sizing"];
        echo json_encode(["devices" => array_keys($z["devices"]), "max_batch_tokens" => $z["max_batch_tokens"]]);');
    $args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
    $php = [];
    for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) $php[] = escapeshellarg($args[$i]);
    $out = (string)shell_exec('env SKEIN_PROFILE=' . escapeshellarg("$dir/profile.json") . ' SKEIN_CACHE_DIR=' . escapeshellarg($dir) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg("$dir/child.php") . ' 2>&1');
    array_map('unlink', glob("$dir/*")); @rmdir($dir);
    $r = json_decode(substr($out, (int)strrpos($out, '{"devices"')), true);
    check(is_array($r), 'the child ran: ' . substr($out, -400));
    check(($r['devices'] ?? null) === ["ggml:$dev"], "the probe's figures are the device's: " . json_encode($r['devices'] ?? null));
    check(($r['max_batch_tokens'] ?? 0) > 64, 'above the floor: ' . ($r['max_batch_tokens'] ?? 'none'));
});

/* (cleanup, the catch narrowing) the sizing's probe catches what means "that many tokens do not fit" (DoesNotFitException, a value too large for the
 * device as a fit reason), nothing else: a bug in a probe (here the model's decoder() throwing a ValueError at its last call of the sizing, inside
 * the halving of the tokens) surfaced as a quietly smaller max_batch_tokens, down to 64 */
t('generator: a bug in a sizing probe surfaces; it is not a smaller max_batch_tokens (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $base = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 2);
    $make = function (int $boomAt) use ($base) {
        $m = new class($base->weights, $base->config, $base->dtype, $base->weights->has('model.language_model.embed_tokens.weight') ? 'model.language_model.' : 'model.', null, 'exact', new Skein\Project(), null, 'normal', 2) extends Skein\models\Qwen3_5 {
            public static int $calls = 0, $boomAt = 0;
            public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Skein\Graph
            {
                if (++self::$calls === self::$boomAt) throw new ValueError('a bug in the probe');
                return parent::decoder($maxLen, $embedInGraph, $sampleK, $slots);
            }
        };
        $m::$calls = 0; $m::$boomAt = $boomAt;
        return $m;
    };
    $m = $make(0);
    new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prewarm' => false]);
    $total = $m::$calls;
    check($total > 3, "the sizing makes the step graph several times: $total");
    $m = $make($total);
    try {
        new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prewarm' => false]);
        check(false, 'the bug in the probe was swallowed');
    } catch (ValueError $e) {
        check($e->getMessage() === 'a bug in the probe', 'the bug surfaces: ' . $e->getMessage());
    }
});

/* (cleanup) a padded piece's graph (and the Generator's zero, clear and sampler graphs) is a graph of its own beside the step graph and is named so:
 * "<model> piece <chunk>", "<model> zero", not a second graph with the model's name (Project::memory() and explain() listed two "chat", the first of them the piece's, with no weights of its own: a test that took the
 * model's row as graphs[0] measured 0 bytes for the model) */
t('generator: the side graphs of a Generator (the padded piece, zero, clear, sampler) have names of their own in the project (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $p = new Skein\Project(['ggml-cpu:0'], backend: 'ggml');
    $m = $p->load(__DIR__ . '/data/qwen3_5-tiny', 'chat', options: ['slots' => 2, 'settings' => ['maxBatchTokens' => 128]]);
    $g = new Skein\models\Generator($m, 400, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 128, 'prewarm' => false]);
    iterator_to_array($g->generate([5, 12, 19], 2), false);
    $names = array_column($p->memory()['graphs'], 'name');
    sort($names);
    check(count($names) === count(array_unique($names)) && in_array('chat', $names, true) && in_array('chat piece 128', $names, true), 'the project lists the model, its piece and its helper graphs (zero, clear, sampler) by names of their own: ' . json_encode($names));
    $rows = array_column($p->memory()['graphs'], 'memory', 'name');
    $w = fn($r) => array_sum(array_column($r ?? [], 'weights'));
    check($w($rows['chat'] ?? null) > 0, "the model's row is the step graph's, with weights: " . json_encode($rows['chat'] ?? null));
});

/* (cleanup, the Error change) an operation the first target cannot run is an Error with libskein's status (Skein\E_UNSUPPORTED) as its code, no longer
 * a ValueError: the sizing's probe widens to the next target (the reference backend) on that code, and a bug in the probe (a ValueError of the
 * model's own) is still rethrown. The probe's catch was `\ValueError`, so the first case failed at the probe ("No target of the placement can run the
 * operation 'pow'") instead of at the Generator's own compile ("Backend 'ggml' cannot run this graph"): the sizing had not widened */
t('generator: the sizing widens to the next target where the first cannot run a step (E_UNSUPPORTED, an Error), and still rethrows a bug in a probe (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $base = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 2);
    $m = new class($base->weights, $base->config, $base->dtype, $base->weights->has('model.language_model.embed_tokens.weight') ? 'model.language_model.' : 'model.', null, 'exact', new Skein\Project(), null, 'normal', 2) extends Skein\models\Qwen3_5 {
        public static bool $boom = false;
        public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Skein\Graph
        {
            if (self::$boom) throw new ValueError('a bug in the probe');
            $g = parent::decoder($maxLen, $embedInGraph, $sampleK, $slots);
            // an integer power: ggml declines it ("pow() of integers"), the reference backend runs it; it feeds the logits, which every probe asks for
            $bad = new Skein\Sum(new Skein\Cast(new Skein\Pow(new Skein\Cast($g->inputs['tokens'], Buffers\DType::Int32), -1), Buffers\DType::Float32));
            $outs = $g->outputs;
            $outs['logits'] = $outs['logits'] + $bad * 0.0;
            return new Skein\Graph($outs);
        }
    };
    $opts = ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prewarm' => false];
    try {
        new Skein\models\Generator($m, 256, $opts);
        echo "     (the step graph ran on ggml-cpu: nothing to widen)\n";
    } catch (Error $e) {
        check($e->getCode() === Skein\E_UNSUPPORTED && str_contains($e->getMessage(), 'cannot run this graph') && !str_contains($e->getMessage(), 'No target of the placement'),
            'the sizing did not widen, or the error is not the unsupported step: ' . get_class($e) . ' code ' . $e->getCode() . ': ' . $e->getMessage());
        check(!$e instanceof ValueError, 'an unsupported step is an Error, not a ValueError');
    }
    $m::$boom = true;
    try {
        new Skein\models\Generator($m, 256, $opts);
        check(false, 'the bug in the probe was swallowed');
    } catch (ValueError $e) {
        check($e->getMessage() === 'a bug in the probe', 'the bug surfaces: ' . $e->getMessage());
    }
});

/* (cleanup 9) a Generator whose caller named no backend and no device runs on the device libskein picks for work that names none (Skein\devices()
 * 'preferred': the default project's), with its states there; it chose ggml's first device by its own rule */
t('generator: with no backend or device named, the states live on the device libskein picked (devices() preferred)', function () {
    $pref = array_values(array_filter(Skein\devices(), fn($d) => $d['preferred']));
    check(count($pref) <= 1, 'at most one preferred device: ' . json_encode(array_column($pref, 'name')));
    if (!$pref || $pref[0]['backend'] !== 'ggml') { echo "     (skipped: the preferred device is not a ggml device)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 2);
    $g = new Skein\models\Generator($m, 64, ['prewarm' => false]);
    $on = (fn() => $this->device?->name)->call($g);
    check($on === $pref[0]['name'], "the Generator's device is the preferred one: $on, preferred {$pref[0]['name']}");
    check(count(iterator_to_array($g->generate([5, 6, 7], 2), false)) === 2, 'it generates');
});

/* (cleanup 9) the sizing's step probes are planned specialised to the inputs they are given: a probe at n tokens gives n tokens (it gave one, whatever n: the
 * token figure was 1 byte and every run's activations were assumed free) */
t('generator: the sizing\'s token figure is the activations of a token, not one byte (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = Skein\models\load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(), slots: 2);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prewarm' => false]);
    $z = $g->memory()['sizing'];
    check(($z['token_bytes'] ?? 0) > 100, 'a token takes more than 100 bytes of activations (it was one): ' . ($z['token_bytes'] ?? 'none'));
});
