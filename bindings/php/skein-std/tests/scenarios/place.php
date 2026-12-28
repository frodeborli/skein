<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* scenario d: a project and its memory, on a synthetic Llama of realistic proportions (sc_synthetic_llm(), ~480 MB; the real models are not on every
 * machine). d1: placed over the card and the CPU under a budget derived from the model's own reported weights (60% of what the card holds alone), on a fixed
 * device profile and estimates only (never the machine's load): the card's part within the budget, the rest on the CPU, the logits the card-alone ones.
 * d2: what a project holds on the card goes back with it (the weights, the plans, the pools: the card's free memory after the project is freed is its
 * starting figure within a slack derived from the run), and a weight already on the card (the embedding, moved before the model is made) is held once, not
 * twice. Needs a card: on the CPU the scenario says so and passes. */
require_once __DIR__ . '/lib.php';
use Buffers\DType;
use Skein\{Project};
use Skein\models\Generator;
use function Skein\models\load;
use function Skein\text\next_token_batch;

/** a project cache directory with a fixed device profile: what the placement decides by (SKEIN_ARRANGE_MEASURED=0), not the machine's load or speeds */
function sc_fixed_profile(string $card): string
{
    $cache = sys_get_temp_dir() . '/sc-profile-' . getmypid(); @mkdir($cache);
    $dev = fn(string $kind, float $bw, float $f32, float $over, float $link, bool $unified) => ['kind' => $kind, 'unified' => $unified, 'run_overhead_us' => $over,
        'op_latency_us' => $unified ? 9.0 : 1.9, 'bw_gbps' => $bw, 'matmul_gflops' => ['f32' => $f32, 'f16' => $f32, 'i8' => $f32], 'link_gbps' => $link] + ($unified ? [] : ['hop_latency_us' => 20.0]);
    file_put_contents("$cache/profile.json", json_encode(['version' => 1, 'mode' => 'quick', 'devices' => [
        "ggml:$card" => $dev('ggml-cuda', 842.2, 25632.9, 35.6, 2.19, false), 'ggml:ggml-cpu:0' => $dev('ggml-cpu', 60.0, 480.2, 40.0, 0.0, true),
        'reference:cpu' => $dev('reference', 15.0, 3.0, 3.0, 0.0, true)]], JSON_PRETTY_PRINT));
    return $cache;
}

sc('d1-placed-under-budget', function () {
    if (!sc_on_card()) { echo "     (the CPU alone: nothing to place over)\n"; return []; }
    $card = sc_device();
    $dir = sc_synthetic_llm();
    $row = []; for ($i = 0; $i <= 8; $i++) $row[] = ($i * 7 + 3) % 1000;
    $in = ['tokens' => next_token_batch($row)['tokens']];
    $base = load($dir)->forward(8);
    $alone = sc_project();
    $want = sc_flat($alone->compute($base, $in, 'logits')[0]);
    $pl = $alone->placement($base, $in);
    $W = 0; foreach ($pl['stages'] as $s) $W += $s['weights'] + $s['state'];
    check($W > 100 << 20, 'the card alone holds ' . sc_mib($W) . ' of weights and state');
    sc_phase('d1 card alone', 4);
    $budget = (int)(0.6 * $W);
    $cache = sc_fixed_profile($card);
    $profile = getenv('SKEIN_PROFILE');
    putenv('SKEIN_PROFILE'); putenv('SKEIN_ARRANGE_MEASURED=0');
    try {
        $p = new Project(["$card" => ['budget' => (string)$budget], 'ggml:ggml-cpu:0'], prefer: 'accuracy', cache: $cache);
        $p->add($base, name: 'placed', backend: 'auto', options: ['devices' => ["ggml:$card", 'ggml:ggml-cpu:0']]);
        $got = sc_flat($p->compute($base, $in, 'logits')[0]);
        $pl = $p->placement($base, $in);
        $on = $cpu = $ws = 0;
        foreach ($pl['stages'] as $s) {
            if ($s['target'] === "ggml:$card") { $on += $s['weights'] + $s['state']; $ws = max($ws, $s['workspace']); }
            if ($s['target'] === 'ggml:ggml-cpu:0') $cpu += $s['weights'];
        }
        check($on <= $budget, 'the card holds ' . sc_mib($on) . ' of weights and state, the budget (60% of ' . sc_mib($W) . ') is ' . sc_mib($budget));
        check($on + $cpu >= 0.95 * $W, 'the card holds ' . sc_mib($on) . ' and the CPU ' . sc_mib($cpu) . ' of the ' . sc_mib($W) . ' of weights: some are nowhere');
        check($cpu > 0, 'nothing on the CPU: the weights of ' . sc_mib($W) . ' went over the budget of ' . sc_mib($budget));
        $n = intdiv(count($want), 9);
        foreach (array_chunk($got, $n) as $k => $r) {   // the greedy token as the card's, or a near tie (the CPU's products round differently)
            $w = array_slice($want, $k * $n, $n);
            check($w[array_search(max($r), $r)] >= max($w) - 1e-2, "row $k: the placed graph picks another token than the card alone");
        }
        close($got, $want, 5e-2, 'placed logits');
        check($p->memory()['refused'] === 0, 'refused');
        $again = sc_flat($p->compute($base, $in, 'logits')[0]);
        check($again === $got, 'the placed graph run again: not bit-identical');
        sc_phase('d1 placed under budget', 4);
    } finally {
        putenv('SKEIN_ARRANGE_MEASURED'); putenv($profile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$profile");
        array_map('unlink', glob("$cache/*") ?: []); @rmdir($cache);
    }
    return [];
});

sc('d2-card-memory', function () {
    if (!sc_on_card()) { echo "     (the CPU alone: no card to measure)\n"; return []; }
    $dev = sc_device();
    $dir = sc_synthetic_llm();
    $prompt = [5, 17, 3, 42, 8];
    // the workload a service repeats: a project made, a model loaded and run, all of it freed
    $work = function (int $k) use ($dev, $dir, $prompt) {
        $before = sc_free();
        $p = sc_project();
        $g = new Generator(load($dir, DType::Float32, project: $p), 64 + 8 * $k, ['backend' => 'ggml', 'device' => $dev]);   // (another length: another plan)
        iterator_to_array($g->generate($prompt, 6), false);
        sc_peak($before);
        unset($g, $p);
    };
    sc_freed($work, 'a model loaded, run and freed');
    sc_phase('d2 freed 3 times', 24);
    // a weight already on the card is held once: the embedding moved before the model is made
    $grow = [];
    $tokens = [];
    foreach (['host', 'card'] as $mode) {
        $before = sc_free();
        $p = sc_project();
        $m = load($dir, DType::Float32, project: $p);
        $emb = null;
        if ($mode === 'card') {
            $name = (fn() => $this->embeddingName())->call($m);
            $t = $m->weights->get($name);
            if ($t instanceof Skein\Expression) $t = $t->compute();
            $emb = $t->buffer->byteLength;
            $on = $t->to(new Skein\ggml\Device($dev));
            $m = load($dir, DType::Float32, weights: $m->weights->withTensors([$name => $on]), project: $p);
        }
        $g = new Generator($m, 64, ['backend' => 'ggml', 'device' => $dev]);
        $tokens[$mode] = iterator_to_array($g->generate($prompt, 6), false);
        $grow[$mode] = $before - sc_free();
        $embBytes = $emb ?? $embBytes ?? 0;
        unset($g, $m, $p, $on, $t);
        gc_collect_cycles();
    }
    check($tokens['host'] === $tokens['card'], 'the tokens with the embedding moved first: ' . json_encode($tokens));
    $extra = $grow['card'] - $grow['host'];
    check($extra <= max(32 << 20, (int)(0.25 * $embBytes)), 'the card holds ' . sc_mib($extra) . ' more with the embedding (' . sc_mib($embBytes) . ') moved there first: a weight on the card is held twice');
    sc_phase('d2 resident weight', 16);
    return [];
});
