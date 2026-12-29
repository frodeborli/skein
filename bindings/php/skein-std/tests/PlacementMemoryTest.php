<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\Input;
use Skein\train\{AdamW, Rng, Trainer};
use function Skein\models\load;
use function Skein\text\next_token_batch;
use Skein\{CrossEntropy, Tanh};

/**
 * per device of a plan that ran: [the plan's estimate (weights + state + activations of its stages), what the compiled stages hold there: each
 * stage's own memory and the inputs and results it is given (its state), and once the largest of the memory the stages share (ggml: the graph's
 * values, one buffer per device)]
 */
function estimate_and_measured(array $p): array
{
    $d = [];
    foreach ($p['stages'] as $k => $s) {
        $r = $p['ran'][$k] ?? null;
        if ($r === null || $s['host_in_place']) continue;
        $x = &$d[$s['target']];
        $x['est'] = ($x['est'] ?? 0) + $s['weights'] + $s['state'] + $s['activations'];
        $x['held'] = ($x['held'] ?? 0) + $r['backend_bytes'] - $r['backend_shared_bytes'] + $s['state'];
        $x['shared'] = max($x['shared'] ?? 0, $r['backend_shared_bytes']);
        unset($x);
    }
    return $d;
}

t('placement memory: the estimate is what the compiled stages hold, per device (memory round: once a stage has run its temporary memory is what its backend measured: within 1% and 4 KB of it, never below) (training steps and forward passes of llama-tiny and qwen3_5-tiny, a classifier); no device needed more than estimated', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $devs = ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'];
    $plans = [];
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        foreach ([8, 32] as $n) {
            $row = []; for ($i = 0; $i <= $n; $i++) $row[] = ($i * 7 + 3) % 100;
            $t = new Trainer(load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: $devs, project: P());
            $t->step(next_token_batch($row));
            $plans["$name training, $n tokens"] = $t->placement();
            $g = load($dir)->forward($n);
            $pb = new Skein\Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => $devs]);
            $in = ['tokens' => next_token_batch($row)['tokens']];
            $pb->compute($g, $in);
            $plans["$name forward, $n tokens"] = $pb->placement($g, $in);
        }
    }
    $rng = new Rng(seed: 3);
    $scores = new Skein\nn\Linear(64, 2, new Tanh(new Skein\nn\Linear(2, 64, 'points', rng: $rng, name: 'l1')), rng: $rng, name: 'l2');
    $t = new Trainer($scores, loss: fn($o, $b) => new CrossEntropy($o, $b['labels']), devices: $devs, project: P());
    $t->step(Skein\data\two_moons(512));
    $plans['a classifier, training'] = $t->placement();
    /* convolutions of Float32 weights at the prefer 'accuracy': their columns and the product of those are in the estimate (the text-to-image
     * project's UNet needed 292 MB more than estimated, which the plan then kept as the card's workspace) */
    $x = new Input('x', DType::Float32, [2, 8, 96, 96]);
    $g = new Skein\Graph(['y' => new Skein\nn\Conv2d(16, 8, 3, new Tanh(new Skein\nn\Conv2d(8, 16, 3, $x, padding: 1, rng: $rng, name: 'c1')), padding: 1, rng: $rng, name: 'c2')]);
    $pb = new Skein\Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => $devs]);
    $in = ['x' => Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i), range(1, 2 * 8 * 96 * 96))))->view(DType::Float32, [2, 8, 96, 96])];
    $pb->compute($g, $in);
    $plans['two convolutions, forward'] = $pb->placement($g, $in);
    /* (0.1.0-beta2) and at the default precision on ggml's CPU, which stages every convolution's columns (im2col): those are in the estimate
     * too (the memory gate's UNet on ggml-cpu held 3.4 times its estimate once conv2d was a named operation) */
    $pc = new Skein\Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $pc->compute($g, $in);
    $plans['two convolutions, forward, on the CPU at the default precision'] = $pc->placement($g, $in);
    foreach ($plans as $what => $p) {
        foreach ($p['beyond_estimate'] as $dev => $b) check($b === 0, "$what: $dev needed $b bytes more than estimated");
        foreach (estimate_and_measured($p) as $dev => $x) check($x['held'] + $x['shared'] <= $x['est'] * 1.01 + 4096, sprintf('%s on %s: %d bytes measured, %d estimated', $what, $dev, $x['held'] + $x['shared'], $x['est']));
    }
});

/** a 12-layer llama made of llama-tiny's two layers repeated (a temp directory the test removes) */
function deep_llama_dir(): string
{
    $dir = sys_get_temp_dir() . '/skein-deep-llama-' . getmypid();
    @mkdir($dir);
    $src = __DIR__ . '/data/llama-tiny';
    $c = json_decode(file_get_contents("$src/config.json"), true);
    $c['num_hidden_layers'] = 12;
    file_put_contents("$dir/config.json", json_encode($c));
    $w = Skein\safetensors\load("$src/model.safetensors")->outputs;
    $out = [];
    foreach ($w as $name => $v) {
        if (!preg_match('/^model\.layers\.(\d+)\.(.*)$/', $name, $m)) { $out[$name] = $v; continue; }
        for ($l = (int)$m[1]; $l < 12; $l += 2) $out["model.layers.$l.$m[2]"] = $v;   // (the two layers, repeated)
    }
    Skein\safetensors\save($out, "$dir/model.safetensors");
    return $dir;
}

t('activation checkpointing saves memory on ggml (round 43): a 12-layer llama at 256 tokens, its training step with checkpointLayers on and off: the measured values of the step (ggml\'s layout of them) fall by more than a third with it and the estimate by more than a quarter, the estimate stays an upper bound; the losses agree; the automatic choice takes it where the step fits only with it, and says what it costs', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml plugin)\n"; return; }
    $dir = deep_llama_dir();
    $row = []; for ($i = 0; $i <= 256; $i++) $row[] = ($i * 7 + 3) % 100;
    $r = [];
    try {
        foreach ([false, true] as $ck) {
            $t = new Trainer(load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: ['ggml:ggml-cpu:0' => '16G'], checkpointLayers: $ck, project: P());   // (a map: a placement, which gives the estimate)
            $loss = $t->step(next_token_batch($row))->value;
            $p = $t->placement();
            foreach ($p['beyond_estimate'] as $dev => $b) check($b === 0, sprintf('checkpointing %s: %s needed %d bytes more than estimated', $ck ? 'on' : 'off', $dev, $b));
            foreach (estimate_and_measured($p) as $dev => $x) {   /* (widen round 14) the estimate an upper bound, and not more than twice what is held: the memory gate's 0.5 .. 1 */
                $q = ($x['held'] + $x['shared']) / $x['est'];
                check($q >= 0.5 && $q <= 1.01, sprintf('checkpointing %s on %s: held / estimate %.3f (%d of %d bytes)', $ck ? 'on' : 'off', $dev, $q, $x['held'] + $x['shared'], $x['est']));
            }
            $r[] = ['loss' => $loss, 'measured' => $p['ran'][0]['backend_shared_bytes'], 'estimated' => $p['stages'][0]['activations'], 'stage' => $p['stages'][0]];
        }
        /* automatic (memory limits are guidance): a cap between the two steps' temporary memory, over what stays (the weights, the optimizer's state, the
         * backend's own memory), and checkpointing is chosen to get under it, with what it costs; the step runs. The cap is derived from the plans (the
         * guesses of the first plan, which the Trainer asks), not a constant. Each Trainer in a project of its own (no program another one compiled) */
        [$off, $on] = [$r[0]['stage'], $r[1]['stage']];
        check($on['temporary_guess'] < $off['temporary_guess'] && $on['stable'] === $off['stable'], 'the temporary memory with and without checkpointing: ' . json_encode([$on['temporary_guess'], $off['temporary_guess']]));
        $base = $off['workspace'] + $off['stable'];
        $mk = fn($cap) => new Trainer(load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: ['ggml:ggml-cpu:0' => (int)$cap], project: new Skein\Project(prefer: 'accuracy'));
        $t = $mk($base + ($off['temporary_guess'] + $on['temporary_guess']) / 2);
        $loss = $t->step(next_token_batch($row))->value;
        $why = implode("\n", $t->placement()['explain']);
        check($t->model->checkpointLayers && is_finite($loss), "automatic: $why");
        check(preg_match('/without it the step\'s temporary memory goes over the devices\' limits, with it it does not\. It computes the 12 layers again in the backward pass: about \d+% more compute per step, and saves about [\d.]+ GB/', $why) === 1, $why);
        // room for the step without it: off. A cap below what stays (weights and state): refused, checkpointing or not
        $t = $mk($base + $off['temporary_guess'] * 1.1);
        $t->step(next_token_batch($row));
        check(!$t->model->checkpointLayers, 'room for the step: checkpointing on');
        $t = $mk($base / 2);
        try { $t->step(next_token_batch($row)); check(false, 'a cap below what stays: ran'); }
        catch (RuntimeException $e) { check($e->getPrevious() instanceof Skein\DoesNotFitException, $e->getMessage()); }
    } finally {
        array_map('unlink', glob("$dir/*"));
        rmdir($dir);
    }
    [$off, $on] = $r;
    check(abs($off['loss'] - $on['loss']) < 1e-4, "losses $off[loss] and $on[loss]");
    /* (widen round 15) the measured values fall by more than a third (8.4 of 18.3 MB on ggml-cpu), the estimate by more than a quarter: since
     * widen round 14 it counts a decomposed loop's copying permutes as values, an upper bound that keeps more of the checkpointed body than ggml's
     * allocator does (18.9 of 25.0 MB, then 17.3 with the permutes ggml reads in place: a weight's transpose read by products, a rope's heads) */
    foreach (['measured' => 2 / 3, 'estimated' => 3 / 4] as $k => $f) check($on[$k] < $off[$k] * $f, sprintf('%s: %.1f MB with checkpointing, %.1f MB without', $k, $on[$k] / 2**20, $off[$k] / 2**20));
});

t('placement memory (round 103): a Generator with slots over a project\'s devices plans its pools as its step graph will run, within the project\'s budgets, the activations included (they were planned in a project of their own: no budgets, a GGUF model\'s weights counted dequantised to Float32; a 40 MB budget gave 64 slots and the step graph did not fit)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the ggml plugin's CPU device)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $f = sys_get_temp_dir() . '/skein-r103-tiny-q8-' . getmypid() . '.gguf';
    Skein\gguf\export(new Skein\safetensors\Weights($dir), $dir, $f, 'q8_0');
    try {
        $proj = new Skein\Project('ggml:ggml-cpu:0=40000000');
        $g = new Skein\models\Generator(load($f, DType::Float32, project: $proj, slots: 'auto'), 64, ['backend' => 'auto', 'devices' => ['ggml:ggml-cpu:0']]);
        $out = [];
        foreach ($g->generate([1, 2, 3], 4) as $t) $out[] = $t;
        // (tp round 2) the step graph as placed, pools and activations included, within the budget (it was `slots < 64`: the probe then charged a
        // whole cache's activations and gave 5 slots; planned for one token, the 64 slots of 16 KB fit beside a run of 51 tokens a row)
        $st = $proj->placement($g->graph(), (fn() => $this->slotPlanInputs($this->slots))->call($g))['stages'];
        $planned = array_sum(array_map(fn($s) => $s['weights'] + $s['state'] + $s['activations'], $st));
        check($g->slots >= 1 && count($out) === 4 && $planned <= 40000000, sprintf('slots %d, tokens %s, %.1f MB planned', $g->slots, json_encode($out), $planned / 1e6));
    } finally { @unlink($f); }
});

t('placement memory (tp round 2): a Generator with slot pools placed over a project\'s devices sizes its pools and its runs from a one-token step, and bounds a run\'s tokens by what the devices hold. The step was planned at the cache\'s length (each stage charged a whole-cache prompt\'s activations: Llama-3.1-8B over three 6 GB L4s fitted no slots), and a run\'s rows were bounded at slots x the prompt chunk whatever max_batch_tokens said. Here llama-tiny, 2 slots, a 4 MB budget: a one-token step and a run of some tens of tokens fit, a 256-token prompt\'s activations do not', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the ggml plugin's CPU device)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $ref = new Skein\models\Generator(load($dir, DType::Float32), 256, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $want = [];
    foreach ($ref->generate(range(1, 40), 6) as $t) $want[] = $t;
    $g = new Skein\models\Generator(load($dir, DType::Float32, project: new Skein\Project('ggml:ggml-cpu:0=4000000'), slots: 2), 256, ['backend' => 'auto', 'devices' => ['ggml:ggml-cpu:0']]);
    $out = [];
    foreach ($g->generate(range(1, 40), 6) as $t) $out[] = $t;
    check($out === $want, 'tokens ' . json_encode([$out, $want]));
    check($g->slots === 2 && $g->maxBatchTokens > 0 && $g->chunk * $g->slots <= $g->maxBatchTokens, "slots {$g->slots}, chunk {$g->chunk}, max_batch_tokens {$g->maxBatchTokens}");
});

t('placement (round 103): a Generator with slots over several devices times the placement\'s plan and each device alone once and takes the fastest, cached in the tuning file: with a second device made slow (the ggml plugin\'s pass_delay_us, a simulated remote device), the other one is taken, and a second Generator reads the choice back', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $was = getenv('SKEIN_TUNE');
    $file = sys_get_temp_dir() . '/skein-r103-trial-' . getmypid() . '.json';
    putenv("SKEIN_TUNE=$file");
    try {
        $opts = ['backend' => 'auto', 'devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'], 'stage_options' => ['ggml' => ['pass_delay_us' => "$gpu[0]=30000"]]];
        // (widen round 6) the slow device's rate is given, not timed: timed, a loaded CPU (4.8 tokens/s) lost to the delayed GPU (194.7); the
        // placement's plan and the CPU are timed
        $trial = $opts + ['_trial_rates' => ["ggml:$gpu[0]" => 1.0]];
        $m = load(__DIR__ . '/data/qwen3_5-tiny', slots: 4);
        $g = new Skein\models\Generator($m, 64, $trial);
        $t = $g->stats()['placement_trial'] ?? null;
        // (the slow device is not taken: the CPU alone, or the placement's plan, which keeps the work off the slow device; on a Mac the plan
        // timed faster than the CPU alone, round 103)
        check(in_array($t['taken'] ?? null, ['ggml:ggml-cpu:0', 'placed'], true), 'taken: ' . json_encode($t));
        check($t['cached'] === false && ($t['tokens_per_second']["ggml:$gpu[0]"] ?? 0) < $t['tokens_per_second'][$t['taken']], json_encode($t));
        $out = [];
        foreach ($g->generate([1, 2, 3], 3) as $x) $out[] = $x;
        check(count($out) === 3, 'generates');
        $g2 = new Skein\models\Generator(load(__DIR__ . '/data/qwen3_5-tiny', slots: 4), 64, $opts);
        check(($g2->stats()['placement_trial']['cached'] ?? null) === true && $g2->stats()['placement_trial']['taken'] === $t['taken'], 'read back: ' . json_encode($g2->stats()['placement_trial'] ?? null));
    } finally {
        putenv($was === false ? 'SKEIN_TUNE' : "SKEIN_TUNE=$was");
        @unlink($file); @unlink("$file.lock");
    }
});

t('placement memory (round 103): Qwen3.8-27B Q4_K_M with 8 slots fits a 24 GB GPU by the estimate, as it does in practice. The named operations ggml runs (gated_delta_rule, causal_conv1d, rope, set_rows) are asked at the sizes the run will have, not decomposed in the estimate (asked with the symbolic sizes unknown, ggml claimed none: 1.1 GB of decompositions), and the pools written in place count once (as inputs, not again as results): 3.2 GB of activations and 2.8 GB of state before, 27.2 GB in all on a 23.7 GB card, and a remote device took the model', function () {
    $f = getenv('SKEIN_QWEN38_27B_GGUF') ?: '';
    $gpu = array_values(array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && str_starts_with($d['name'], 'ggml-cuda') && $d['memory_bytes'] >= 23e9));
    if (!is_file($f) || !$gpu) { echo "     (skipped: set SKEIN_QWEN38_27B_GGUF to Qwen3.8-27B-Q4_K_M.gguf; it needs a ggml-cuda GPU of 24 GB)\n"; return; }
    ini_set('memory_limit', '-1');
    $t = 'ggml:' . $gpu[0]['name'];
    $m = load($f, DType::Float32, project: new Skein\Project($t), slots: 8);
    $g = new Skein\models\Generator($m, 200, ['backend' => 'auto', 'devices' => [$t]]);
    $st = $m->project()->placement($g->graph(), (fn() => $this->slotPlanInputs(8))->call($g))['stages'][0];
    $all = $st['weights'] + $st['state'] + $st['activations'] + $st['workspace'];
    check($st['acts_decomp'] === 0, 'decomposed in the estimate: ' . $st['acts_decomp'] . ' bytes');
    check($all <= $st['available'], sprintf('%.2f GB planned on %.2f GB', $all / 1e9, $st['available'] / 1e9));
});

t('placement (round 103): a Qwen3.5 Generator with slot pools as a pipeline over a GPU and the CPU (placement pipeline: the stages keep the symbolic sizes) generates the tokens of one device; ggml claims gated_delta_rule with the rows and tokens unknown (it was decomposed there, and the decomposition needs the number of tokens: "must be known when the graph is built")', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $one = new Skein\models\Generator(load(__DIR__ . '/data/qwen3_5-tiny', slots: 2), 64, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $two = new Skein\models\Generator(load(__DIR__ . '/data/qwen3_5-tiny', slots: 2), 64, ['backend' => 'auto', 'devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'], 'placement' => 'pipeline']);
    $a = $b = [];
    foreach ($one->generate([5, 6, 7, 8], 6) as $x) $a[] = $x;
    foreach ($two->generate([5, 6, 7, 8], 6) as $x) $b[] = $x;
    check($a === $b, json_encode([$a, $b]));
});

t('placement (round 103): a Qwen3.5 Generator without slots, placed as a pipeline over a GPU and the CPU with its gated delta rules pinned to the CPU (two devices, several stages), prefills a 64-token prompt and generates the tokens of one device. Its rows are not independent (one cache for the call), so the placer runs it, not a pipeline, and is placed for each shape: placed once with the sizes unknown, every static-shape target refused its stages ("No target of the placement can run the operation \'dim\'"; the forced 27B pipeline\'s prefill: \'cast\')', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $p = array_map(fn($i) => 1 + ($i * 7) % 100, range(0, 63));
    $two = new Skein\models\Generator(load($dir), 200, ['backend' => 'auto', 'devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'], 'placement' => 'pipeline',
        'pins' => ['gated_delta_rule' => 'ggml:ggml-cpu:0', 'attention_kv' => "ggml:$gpu[0]"]]);
    $one = new Skein\models\Generator(load($dir), 200, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $a = iterator_to_array($one->generate($p, 4), false);
    $b = iterator_to_array($two->generate($p, 4), false);
    check($a === $b, json_encode([$a, $b]));
});

t('project (round 103): a run that runs out of memory on a device again each time room is made fails, after a few tries: a second Generator over the same weights whose compile brings them back to the device and then has no memory (the ggml plugin\'s test hook pass_delay_us=-2). It looped: the room made moved the first Generator\'s weights off, the compile brought them back, and so on (Qwen3.8-27B with 64 slots on a 3090: 2.5 days)', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: it needs a GPU of the ggml plugin)\n"; return; }
    $proj = new Skein\Project("ggml:$gpu[0]");
    $a = load(__DIR__ . '/data/qwen3_5-tiny', DType::Float32, project: $proj);
    $ga = new Skein\models\Generator($a, 64, ['backend' => 'ggml', 'device' => $gpu[0]]);
    foreach ($ga->generate([1, 2], 2) as $_) {}
    $t = microtime(true);
    $thrown = null;
    try {
        $gb = new Skein\models\Generator($a, 64, ['backend' => 'ggml', 'device' => $gpu[0], 'pass_delay_us' => "$gpu[0]=-2"]);
        foreach ($gb->generate([1, 2], 2) as $_) {}
    } catch (\Throwable $e) { $thrown = $e; }
    preg_match('/moved off a device (\d+) times?/', $proj->explain(), $mm);   // ("1 time": compiler round 2's fusion made it once)
    check(($thrown instanceof \Skein\DoesNotFitException || $thrown instanceof \RuntimeException) && str_contains($thrown->getMessage(), 'pass_delay_us=-2'), 'the error: ' . ($thrown ? get_class($thrown) . ': ' . $thrown->getMessage() : 'none'));
    check(microtime(true) - $t < 10 && (int)($mm[1] ?? 99) <= 4, sprintf('%.1f s, weights moved off %s times', microtime(true) - $t, $mm[1] ?? '?'));
});

t('placement memory (memory limits are guidance): a cap is for what stays (weights, the KV cache): a Generator whose weights do not fit it is refused; one whose weights and state fit but not the prefill chunk\'s temporary activations runs, the chunk kept, and gives the tokens it gives uncapped (it was refused, or its chunk halved, by a guess of memory that is only held while a run lasts). A real out-of-memory of a backend still halves the chunk (oom_*.phpt)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the ggml plugin's CPU device)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $prompt = array_map(fn($i) => 1 + $i % 50, range(0, 255));
    $gen = fn($cap) => new Skein\models\Generator(load($dir, DType::Float32, project: new Skein\Project()), 512, ['backend' => 'auto', 'devices' => $cap === null ? ['ggml:ggml-cpu:0'] : ['ggml:ggml-cpu:0' => (int)$cap], 'prefillChunk' => 256]);
    $toks = function ($g) use ($prompt) { $o = []; foreach ($g->generate($prompt, 4) as $t) $o[] = $t; return $o; };
    $bd = fn(array $b) => json_encode(array_intersect_key($b, ['weights' => 1, 'state' => 1, 'activations' => 1, 'available' => 1]));
    $want = $toks($gen(null));
    // the weights do not fit: refused (by the step graph's placement, which the Generator makes first)
    $b = null;
    try { $gen(1024); } catch (Skein\DoesNotFitException $e) { $b = $e->breakdown; }
    check($b !== null && $b['weights'] > $b['available'], 'weights short: ' . ($b === null ? 'not refused' : $bd($b)));
    // room for the step graph (its weights, its state and its temporary memory), not for the 256-token chunk's: runs, the chunk kept
    $g = $gen(($b['weights'] + $b['state'] + $b['activations']) * 1.05);
    $got = null;
    try { $got = $toks($g); } catch (Skein\DoesNotFitException $e) { $got = $e->getMessage() . ' ' . $bd($e->breakdown); }
    check($got === $want && $g->chunk === 256, "the chunk's activations over the cap: chunk {$g->chunk}, tokens " . json_encode($got) . ' want ' . json_encode($want));
    // room for the weights and the state only: runs too
    $g = $gen($b['weights'] + $b['state'] + 4096);
    $got = null;
    try { $got = $toks($g); } catch (Skein\DoesNotFitException $e) { $got = $e->getMessage() . ' ' . $bd($e->breakdown); }
    check($got === $want, 'room for what stays only: ' . json_encode($got) . ' want ' . json_encode($want));
});

t('placement memory (compiler round 14): a training step\'s temporary memory as the plan has it before the first run is what its backend measured after it (the new weights and moments an AdamW stage writes into the tensors they came from were laid out as values of the graph until the first run: Qwen3-0.6B 9.7 GB guessed for 3.7 held); a second Trainer of the same model in the process too (its estimate\'s prepared stage, begun without the destinations, was taken by the run\'s plan)', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $row = []; for ($i = 0; $i <= 16; $i++) $row[] = ($i * 7 + 3) % 100;
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) foreach (['first', 'second'] as $which) foreach ([["ggml:$gpu[0]"], ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']] as $devs) {
        $t = new Trainer(load(__DIR__ . "/data/$name"), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: $devs, project: P());   // (P(): prefer 'accuracy', no precision measured here for the tests that check when it is)
        $t->step(next_token_batch($row));
        $state = 0;
        foreach ($t->placement()['stages'] as $s) {
            if (!empty($s['host_in_place'])) continue;
            $state += $s['state'];
            check($s['temporary_source'] === 'measured' && abs($s['temporary_guess'] - $s['temporary']) <= max(4096, 0.01 * $s['temporary']),
                "$name, the $which Trainer on " . count($devs) . " devices, $s[target]: guess $s[temporary_guess], $s[temporary_source] $s[temporary]");
        }
        check($state > 0, "$name: the step has state");
    }
});

t('placement() with $into (widen round 15): a result a run writes into its input\'s tensor counts as that memory, before any run has shown it; the Trainer\'s automatic checkpointing asks the plan of the step as it runs', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the CPU of the ggml plugin)\n"; return; }
    $n = 1 << 18;
    $x = (new Buffers\Buffer(4 * $n))->view(DType::Float32, [$n]);
    $g = new Skein\Graph(['y' => new Skein\Add(new Input('x', DType::Float32, [$n]), 1.0)]);
    $state = fn(array $p) => array_sum(array_column($p['stages'], 'state'));
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    $p->add($g);
    $own = $state($p->placement($g, ['x' => $x]));
    $in = $state($p->placement($g, ['x' => $x], ['y' => $x]));
    $other = $state($p->placement($g, ['x' => $x], ['y' => (new Buffers\Buffer(4 * $n))->view(DType::Float32, [$n])]));
    check($own >= 8 * $n && $in === $own - 4 * $n && $other === $own, "state: results of their own $own, written into x $in, into another tensor $other");
    try { $p->placement($g, ['x' => $x], ['z' => $x]); check(false, 'an unknown output: no error'); } catch (Throwable $e) { check(str_contains($e->getMessage(), "Unknown output 'z'"), get_class($e) . ': ' . $e->getMessage()); }
});

t('trainable parameters leave only their values on the device (compiler round 17). Each first value was computed by a one-off recipe whose plan held the checkpoint\'s tensor on the device, and the plan stayed for the request: a trainable Qwen3-0.6B left 2.4 GB of them on the card beside its 3.0 GB of values, on a card capped at 12.31 GB for the training step', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda')));
    $held = function () { foreach (explode("\n", (string)@shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null')) as $l) { $f = array_map('trim', explode(',', $l)); if (count($f) == 2 && (int)$f[0] === getmypid()) return (int)$f[1] * 1048576; } return 0; };
    if (!$gpu) { echo "     (skipped: needs ggml-cuda)\n"; return; }
    $project = new Skein\Project(["ggml:$gpu[0]"]);
    $project->compute(new Skein\Tanh(Buffers\Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [2])));   // (the device's context is made)
    $before = $held();
    if (!$before) { echo "     (skipped: nvidia-smi does not list this process)\n"; return; }
    $dir = sys_get_temp_dir() . '/skein-params-' . getmypid();
    @mkdir($dir);
    $N = 1 << 23;   // 32 MB a tensor in Float32
    $w = [];
    foreach (['a', 'b', 'c'] as $i => $n) $w[$n] = Buffers\Buffer::fromString(str_repeat(pack('g*', 0.5 + $i, -1.0), $N >> 1))->view(DType::Float32, [$N >> 10, 1 << 10]);
    Skein\safetensors\save($w, "$dir/model.safetensors");
    try {
        $p = new Skein\train\Parameters($dir);
        $p->project = $project;
        foreach ($w as $n => $_) $p->converted($n, DType::Float32);
        $values = array_sum(array_map(fn($v) => $v->buffer->byteLength, $p->values));
        $used = $held() - $before;
        check(count($p->values) === 3 && !$p->values['b']->buffer->device->hostAccessible, 'three values on the device');
        check(abs($p->values['c'][5][0] - 2.5) < 1e-6 && abs($p->values['c'][5][1] + 1.0) < 1e-6, 'the checkpoint\'s numbers');
        check($used <= 1.25 * $values + (16 << 20), sprintf('the card holds %.0f MiB for %.0f MiB of values', $used / 1048576, $values / 1048576));
    } finally {
        @unlink("$dir/model.safetensors"); @rmdir($dir);
    }
});

t('training over two devices (compiler round 16): the optimizer\'s state lives where the plan reads it. Made beside its value on the first GPU, the moments of an update the plan gave to the CPU stayed on the card: a capped Qwen3-0.6B step moved 8.5 GB through the host every step (14.2 s; 6.7 s with the moments on the CPU) and the card held 5 GB more than the plan counted. A 12-layer llama with its updates pinned to the CPU: after the first step every moment is on the CPU, a step hands over no more than the values and their gradients, and the losses are those of one device', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu || !in_array('ggml-cpu:0', $ggml, true)) { echo "     (skipped: needs a GPU and ggml-cpu:0)\n"; return; }
    $dir = deep_llama_dir();
    $row = []; for ($i = 0; $i <= 64; $i++) $row[] = ($i * 7 + 3) % 100;
    $mk = fn(array $devices, array $options) => new Trainer(load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), precision: DType::Float32, devices: $devices, options: $options, checkpointLayers: false);
    $one = $mk(["ggml:$gpu[0]"], []);
    /* (compiler round 17) the products pinned to the GPU as the updates are to the CPU: with only the updates pinned, whether the plan used the
     * GPU at all was the planner's estimate for a model this small (16.2 ms on the CPU alone against 15.3 ms split, by the speeds an empty
     * cache directory measures: "picked one device", and the test failed where the gates' shared cache made it pass) */
    $two = $mk(["ggml:$gpu[0]", 'ggml:ggml-cpu:0'], ['pins' => ['adamw' => 'ggml:ggml-cpu:0', 'matmul' => "ggml:$gpu[0]"]]);
    $b = next_token_batch($row);
    for ($s = 0; $s < 3; $s++) {
        [$l1, $l2] = [$one->step($b)->value, $two->step($b)->value];
        check(abs($l1 - $l2) <= 2e-3 * max(1.0, abs($l1)), "step $s: the loss over two devices $l2, on one $l1");
    }
    $p = $two->placement();
    check(count(array_unique(array_column($p['stages'], 'device'))) === 2, 'the pinned plan runs on ' . implode(', ', array_unique(array_column($p['stages'], 'device'))));
    $state = (new ReflectionObject($two))->getProperty('state')->getValue($two);
    $away = array_keys(array_filter($state, fn($t) => ($t->buffer->device->name ?? 'host') !== 'ggml-cpu:0'));
    check(!$away, count($away) . ' of ' . count($state) . ' moments are not on ggml-cpu:0, where their update runs: ' . implode(', ', array_slice($away, 0, 3)));
    $values = array_sum(array_map(fn($v) => $v->buffer->byteLength, $two->values()));
    $moved = $p['handover']['bytes_per_run'];
    check($moved <= 3.2 * $values, sprintf('a step hands %.2f MB over, the values are %.2f MB: more than the values down, their gradients down and the new values up', $moved / 1e6, $values / 1e6));
});
