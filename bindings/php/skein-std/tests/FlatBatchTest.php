<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\models\load;

require_once __DIR__ . '/flat.inc';

$flatTargets = ['reference', 'ggml-cpu:0'];   // (ggml-cuda: the plugin's own kernels of the flat forms: varlen attention, the slot kernels of the gated delta rule and the convolution)
if (in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) $flatTargets[] = 'ggml-cuda:0';
foreach ($flatTargets as $backend) {
    t("flat batch (compiler 4, item 1+4): llama-tiny's flat decoder of two sequences (7 and 3 prompt tokens, then three decode steps together) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);
        check($d <= 1e-5, sprintf('largest difference %.2e', $d));
    });
    t("flat batch (compiler 4, item 1+4): the padding rows point at the pools' spare row; pointed at a real sequence's slot, their unchanged write-back undoes that sequence's own (its logits go wrong), on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $set = $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [];
        $spare = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $set);
        $bad = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, 1, $set);
        check($spare <= 1e-5 && $bad > 1e-2, sprintf('spare row %.2e, at slot 1 %.2e', $spare, $bad));
    });
    t("flat batch (compiler 4, item 1+4): qwen3_5-tiny's flat decoder (gated delta rule, short convolution and attention layers over the flat batch) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/qwen3_5-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);   // (ggml: Float32 products, as ModelsTest's mload())
        check($d <= 1e-4, sprintf('largest difference %.2e', $d));
    });
    foreach (['llama-tiny' => 'llama.skein', 'qwen3_5-tiny' => 'qwen3_5.skein'] as $tiny => $file) {
        t("flat batch (compiler 4, item 1+4): the shipped recipe models/llm/$file's flat step (flatDecoder(cfg): attentionFlat, causalConv1dFlat, gatedDeltaRuleFlat) on $tiny gives each sequence the logits the class's slot decoder gives on the reference backend, on $backend", function () use ($backend, $tiny, $file) {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots(__DIR__ . "/data/$tiny", $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], null, dirname(__DIR__, 4) . "/models/llm/$file");
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
            // (each layer's flat call is libskein's named operation, not its definition token by token)
            $m = load(__DIR__ . "/data/$tiny");
            $named = $m->withRecipe()->recipe()->explain(true)['named'];
            $types = $m->config['layer_types'] ?? array_fill(0, $m->config['num_hidden_layers'], 'full_attention');
            $lin = count(array_filter($types, fn($t) => $t === 'linear_attention'));
            $want = ['attentionFlat' => count($types) - $lin] + ($lin ? ['causalConv1dFlat' => $lin, 'gatedDeltaRuleFlat' => $lin] : []);
            check(array_intersect_key($named, $want) == $want, 'named: ' . json_encode($named));
        });
    }
    t("flat batch (compiler 4, item 1+4): a tiny Gemma 3's flat decoder (local layers with a sliding window of 4, a global one, the sandwich norms) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gemma3-' . getmypid() . '.gguf';
        gemma3_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny Gemma 4's flat decoder (sliding and global layers of two head widths, a layer reading an earlier one's keys and values, per-layer embeddings) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gemma4-' . getmypid() . '.gguf';
        gemma4_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny gpt-oss's flat decoder (attention sinks, a sliding window of 4 on every other layer, biases, the chosen experts of each token) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gptoss-' . getmypid() . '.gguf';
        gptoss_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny LFM3's flat decoder (short convolutions read in each token's own sequence, gated sliding and global attention) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-lfm3-' . getmypid() . '.gguf';
        lfm3_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny Nemotron-H's flat decoder (Mamba2 mixers whose convolution and state space scan read each token's own sequence, attention, an MLP) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-nemotronh-' . getmypid() . '.gguf';
        nemotronh_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
}

// (compiler 4, item 1+4) every builder with a flat decoder through a Generator of slot pools: sequences that come together share the flat batch's
// passes (prompts and decode steps in one run) and each gets the tokens of its own run on a Generator without slots
$flatModels = ['llama-tiny' => fn() => __DIR__ . '/data/llama-tiny', 'qwen3_5-tiny' => fn() => __DIR__ . '/data/qwen3_5-tiny', 'gemma3' => 'gemma3_tiny', 'gemma4' => 'gemma4_tiny',
    'gpt-oss' => 'gptoss_tiny', 'lfm3' => 'lfm3_tiny', 'nemotron-h' => 'nemotronh_tiny',
    'llama.skein' => fn() => __DIR__ . '/data/llama-tiny', 'qwen3_5.skein' => fn() => __DIR__ . '/data/qwen3_5-tiny'];   // (the shipped recipes' flat steps: withRecipe())
t("flat batch (compiler 4, item 1+4): a Generator of 3 slots over each builder's flat decoder (" . implode(', ', array_keys($flatModels)) . "), on ggml-cpu: 4 sequences of 2 to 11 prompt tokens at once (the fourth waits for a slot) share passes, and each gets the tokens of its run alone", function () use ($flatModels) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $opts = ['backend' => 'ggml', 'device' => 'ggml-cpu:0'];
    foreach ($flatModels as $name => $make) {
        $f = null;
        if (is_string($make)) { $f = sys_get_temp_dir() . "/flat-gen-$name-" . getmypid() . '.gguf'; $make($f); $dir = $f; } else $dir = $make();
        try {
            $v = load($dir, DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->vocabSize();
            $prompts = array_map(fn($k) => array_map(fn($i) => (3 + 7 * $i + 13 * $k) % $v, range(0, [2, 11, 5, 8][$k] - 1)), range(0, 3));
            $solo = new Skein\models\Generator(load($dir, DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0'])), 64, $opts);
            $want = [];
            foreach ($prompts as $k => $pr) { $solo->reset(); $want[$k] = iterator_to_array($solo->generate($pr, 5), false); }
            // (every run returns to its fiber at once, async_min_ns 0: a tiny model's runs are short enough to run synchronously, and a fiber that
            // never waits lets no other sequence join its passes)
            $gp = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]);
            $gm = load($dir, DType::Float32, project: $gp, slots: 3, recipe: str_ends_with($name, '.skein') ? dirname(__DIR__, 4) . "/models/llm/$name" : null);   // (a .skein: a RecipeLM, the recipe alone)
            $g = new Skein\models\Generator($gm, 64, $opts);
            $got = flat_fibers(array_map(fn($pr) => fn() => iterator_to_array($g->generate($pr, 5), false), $prompts));
            $fl = $g->stats()['flat'] ?? null;
            check($fl !== null && $fl['coalesced_passes'] > 0, "$name: the flat batch's passes of several sequences: " . json_encode($fl));
            foreach ($got as $k => $tk) check($tk === $want[$k], "$name: sequence $k " . json_encode($tk) . ', alone ' . json_encode($want[$k]));
        } finally {
            if ($f) @unlink($f);
        }
    }
});

// (compiler 4, item 1+4, regression) a pass's results wake every member's fiber, and the first back used to start the next pass alone: 8 decoding
// streams ran 2 passes a step (80 passes for 40 steps, 27.8 ms between tokens at 16 streams on the 8B against 13.6 for one pass a step). Before a
// pass the driver now yields while the sequences the last one gave a result come back (flatGather())
t('flat batch (compiler 4, item 1+4): 8 sequences decoding together share one pass a step, on ggml-cpu', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = load(__DIR__ . '/data/llama-tiny', DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]), slots: 8);
    $g = new Skein\models\Generator($m, 128, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    [$S, $T] = [8, 40];
    flat_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate([1, 2, 3], 2), false), range(0, $S - 1)));   // (the plans made)
    $a = $g->stats()['flat'];
    flat_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate([1 + $k], $T), false), range(0, $S - 1)));
    $b = $g->stats()['flat'];
    [$passes, $rows] = [$b['passes'] - $a['passes'], $b['rows'] - $a['rows']];
    check($rows === $S * $T && $passes <= $T + 4, "$passes passes of $rows sequences for $T steps of $S streams");
});

// (compiler 4, item 1+4, regression) a sequence that ends is not waited for: the pass after it holds the others still decoding. The gather
// expected every member of the last pass back, the ended ones too; the first fiber back then ran its pass alone each time others ended (16
// streams on the 8B: the last tokens of three waited 14 ms, a pass of one and then theirs)
t('flat batch (compiler 4, item 1+4): sequences ending at different steps leave the others in one pass a step, on ggml-cpu', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $m = load(__DIR__ . '/data/llama-tiny', DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]), slots: 8);
    $g = new Skein\models\Generator($m, 128, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $lens = [6, 8, 10, 12, 14, 16, 30, 30];
    flat_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate([1, 2, 3], 2), false), range(0, 7)));   // (the plans made)
    $a = $g->stats()['flat'];
    flat_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate([1 + $k], $lens[$k]), false), range(0, 7)));
    $b = $g->stats()['flat'];
    [$passes, $rows] = [$b['passes'] - $a['passes'], $b['rows'] - $a['rows']];
    check($rows === array_sum($lens) && $passes <= max($lens) + 3, "$passes passes of $rows sequences for " . max($lens) . ' steps (6 sequences ending at 6 steps)');
});

// (compiler 4) a Generator makes the counts of its flat passes ready in the background (Project::readyInBackground(): the plan of the count made
// from the bound's, the CUDA graph of a pass of single tokens captured): once ready, the first pass of a count's decoding rows replays its graph.
// Before, a count's first pass made its plan and ran directly, its second captured: 16 streams' first decode passes at a count new to them took
// 7.6 and 9.0 ms against 5.9 (the 8B's ITL max). (Timed here, llama-tiny's first passes take 0.6 to 1.3 ms with readiness, 2.5 to 3.8 without,
// and a pass after another count's 0.4 to 0.9: too close to check by time)
if (in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) t('flat batch (compiler 4): after the counts are ready, the first passes of single tokens at the counts of the ladder up to 16 replay CUDA graphs made before (none is captured, no plan of a count is made), and only those decode counts hold CUDA graphs (the counts above them their plans only), on ggml-cuda', function () {
    $m = load(__DIR__ . '/data/llama-tiny', project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']), slots: 16);
    $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
    (function () { foreach ($this->flatReadying as [, $job]) $job->wait(); $this->flatLanded(); })->call($g);
    check(array_slice($g->stats()['flat']['ready'], 0, 5) === [1, 2, 4, 8, 16] && !$g->stats()['flat']['ready_failed'], 'ready: ' . json_encode($g->stats()['flat']));
    $info = function () use ($g) {   // (the bounded plan's: its plans of counts and their CUDA graphs)
        foreach ($g->stats()['flat']['plans'] ?? [] as $p) if (isset($p['backend_info']['run_count_plans']) && $p['backend_info']['run_count_plans'] > 0) return $p['backend_info'];
        return null;
    };
    $pass = fn(int $c) => (function () use ($c) {
        $rows = array_map(fn($k) => (object)['slot' => $k, 'pos' => 3, 'tokens' => [7 + $k], 'logits' => false], range(0, $c - 1));
        [$in, $into] = $this->flatIo($rows);
        $t0 = hrtime(true);
        $this->project->computeInto($this->fgraph, $into, $in);
        $into['next']->jsonSerialize();   // (its run done)
        return (hrtime(true) - $t0) / 1e6;
    })->call($g);
    $a = $info();
    // (the counts above the decode counts made ready as plans only, no CUDA graph: with graphs at all 70 counts, Qwen4-35B-A3B's Generator held 2.4 GB
    // more than serving ever needed)
    $decode = count(array_filter($g->stats()['flat']['ready'], fn($c) => $c <= 16));
    check($a !== null && $a['run_count_plans'] > $decode && $a['run_count_graph_captures'] <= $decode, 'graphs only at the decode counts: ' . json_encode([$a['run_count_plans'] ?? null, $a['run_count_graph_captures'] ?? null, $decode]));
    $ms = [];
    foreach ([2, 4, 8, 16] as $c) $ms[$c] = round($pass($c), 2);
    $b = $info();
    check($a !== null && $b['run_count_plans'] === $a['run_count_plans'] && $b['run_count_graph_captures'] === $a['run_count_graph_captures'] && $b['run_count_graph_replays'] === $a['run_count_graph_replays'] + 4,
        'the first passes (ms ' . json_encode($ms) . '): plans of counts, captures and replays ' . json_encode([$a['run_count_plans'] ?? null, $a['run_count_graph_captures'] ?? null, $a['run_count_graph_replays'] ?? null]) . ' then ' . json_encode([$b['run_count_plans'] ?? null, $b['run_count_graph_captures'] ?? null, $b['run_count_graph_replays'] ?? null]));
});

// (compiler 4, regression) each plan of a count made from the bound's held its own output rows of the flat attention ([D * H, N + 1] Float32 a
// layer, in its inputs' memory): a Generator's ladder of 70 counts on Qwen3-8B held 19.5 GB of them. They are the bound plan's now (its rows hold
// a smaller count's; the two never run at once). Qwen2.5 0.5B (24 layers of 896): per count they would take 84 KiB a token, 2.6 GB for these
t('flat batch (compiler 4, regression): the plans of a Generator\'s counts share the bound plan\'s output rows: prompts at 60 counts add a fraction of what rows of their own would take (ggml-cuda, nvidia-smi, Qwen2.5 0.5B)', function () {
    $dir = rtrim(getenv('SKEIN_MODELS') ?: getenv('HOME') . '/models', '/') . '/qwen2.5-0.5b';
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true) || !is_dir($dir) || @shell_exec('command -v nvidia-smi') === null) { echo "     (skipped: it needs ggml-cuda, nvidia-smi and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $mine = function () { foreach (explode("\n", trim((string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits'))) as $l) { $f = array_map('trim', explode(',', $l)); if ((int)$f[0] === getmypid()) return (int)($f[1] ?? 0); } return 0; };
    $m = load($dir, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']), slots: 4);
    $g = new Skein\models\Generator($m, 2048, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
    $prompt = fn(int $n) => array_map(fn($i) => 100 + ($i * 37) % 5000, range(1, $n));
    iterator_to_array($g->generate($prompt(5), 1), false);   // (the device's pools and libraries: held before the measurement)
    $before = $mine();
    $tokens = 0;
    for ($n = 17; $n <= 961; $n += 16) { iterator_to_array($g->generate($prompt($n), 1), false); $tokens += $n + 16; }   // (a prompt pass at each count of 16 more)
    $grew = $mine() - $before;
    $own = (int)($tokens * 896 * 4 * 24 / 1048576);
    check($grew < $own / 4, sprintf('prompts at 60 counts: the device memory grew by %d MiB (rows of their own: %d MiB)', $grew, $own));
});

// (compiler 4, item 1+4) prompts of any length make a bounded number of plans: with a bounded plan (llama-tiny on ggml-cpu) one for every count
// above 1 and the count 1's; where the plans are per count (qwen3_5-tiny's gated delta rule on ggml-cpu: its decomposition needs the count) one
// for each count of the ladder up to the bound (1, 2, 4, 8, 16, then multiples of 16: Generator::flatCount()), each made once. After the first
// prompts no fusion pass, no kernel compiled and no plan made
t('flat batch (compiler 4, item 1+4): prompts of random lengths make at most one plan per count of the ladder, all made once: none after the first 200 prompts, on ggml-cpu', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    foreach (['llama-tiny' => 2, 'qwen3_5-tiny' => null] as $tiny => $most) {
        $m = load(__DIR__ . "/data/$tiny", project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']), slots: 4);
        $g = new Skein\models\Generator($m, 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
        if ($most === null) for ($c = 1, $most = 0, $bound = $g->stats()['flat']['bound']; $c <= $bound; $c = $c < 16 ? $c * 2 : $c + 16) $most++;
        $v = $m->vocabSize();
        $counts = function () use ($g) {
            $ex = (fn() => $this->project->explain())->call($g);
            preg_match('/(\d+) fusion passes, (\d+) kernel sources compiled/', $ex, $mm);
            return [(int)($mm[1] ?? 0), (int)($mm[2] ?? 0), count($g->stats()['plans'] ?? [])];
        };
        mt_srand(5);
        $some = function (int $k) use ($g, $v) { for ($i = 0; $i < $k; $i++) { $n = mt_rand(2, 240); iterator_to_array($g->generate(array_map(fn($j) => ($j * 7 + $i) % $v, range(1, $n)), 1), false); } };
        $some(200);
        $a = $counts();
        $some(100);
        $b = $counts();
        check($a[2] <= $most, "$tiny: {$a[2]} plans after 200 prompts (at most $most)");
        check($b === $a, "$tiny: 100 more prompts: fusion passes, kernels and plans " . json_encode($a) . ' then ' . json_encode($b));
    }
});
