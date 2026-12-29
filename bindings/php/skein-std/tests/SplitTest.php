<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* One model split over several devices (ggml-cuda, ggml-vulkan and ggml-cpu in one placement): the results equal one device's within the
 * numerics of the devices (bit-identity is expected within one device only), for the forward pass, gradients, training steps, a decode with
 * its KV cache split over the devices, and slot pools batched across them. The splits are forced with pins (each kind of operation on its own
 * device), so the program is cut at many odd places: a hand-over between devices every few operations. */

use Buffers\DType;
use Skein\{Graph, Input};
use Skein\train\{AdamW, Parameters, SGD, Schedule};
use function Skein\models\load;
use Skein\{Abs, Cast, CrossEntropy, MatMul, Max, Slice, Sum, Tanh};

/** the ggml targets of this machine's GPUs and CPU, or null when it has fewer than two GPUs and a CPU */
function split_targets(): ?array
{
    $d = Skein\backends()['ggml'] ?? [];
    $gpus = array_values(array_filter($d, fn($x) => !str_starts_with($x, 'ggml-cpu')));
    $cpu = array_values(array_filter($d, fn($x) => str_starts_with($x, 'ggml-cpu')));
    return count($gpus) >= 2 && $cpu ? ['a' => "ggml:$gpus[0]", 'b' => "ggml:$gpus[1]", 'c' => "ggml:$cpu[0]"] : null;
}

/** placements that cut a model at many places: [name => backend options] */
function split_placements(array $T): array
{
    $devs = [$T['a'], $T['b'], $T['c']];
    return [
        'products on GPU a, norms on GPU b, activations on the CPU' => ['devices' => $devs, 'pins' => ['matmul' => $T['a'], 'rms_norm' => $T['b'], 'silu' => $T['c']]],
        'products on GPU b, norms on the CPU, attention on GPU a' => ['devices' => $devs, 'pins' => ['matmul' => $T['b'], 'rms_norm' => $T['c'], 'attention' => $T['a'], 'attention_kv' => $T['a']]],
    ];
}

/** a result's values (from a device's memory too) */
function host_flat(Buffers\Tensor $t): array
{
    return flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
}

/** the largest difference relative to the largest magnitude of $want */
function rel_diff(array $got, array $want): float
{
    $d = 0.0; $m = 0.0;
    foreach ($want as $i => $w) { $d = max($d, abs($got[$i] - $w)); $m = max($m, abs($w)); }
    return count($got) === count($want) ? $d / max($m, 1e-30) : INF;
}

t('split: forward logits and gradients of llama-tiny and qwen3_5-tiny cut over two GPUs and the CPU: as close to the reference backend as the devices are on their own (each output within twice the largest single-device difference, plus 1e-4 of the largest value)', function () {
    if (!($T = split_targets())) { echo "     (skipped: needs two GPUs and the CPU in the ggml plugin)\n"; return; }
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        $P = new Parameters($dir);
        $m = load($dir, weights: $P);
        $tok = [5, 17, 3, 42, 8, 99, 1, 23];
        $logits = $m->forward(8)->outputs['logits'];
        $loss = new CrossEntropy(new Slice($logits, [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $wrt = array_slice($P->inputs, 0, 3, true) + array_slice($P->inputs, -2, 2, true);
        $g = new Graph(['logits' => $logits] + Skein\grad($loss, $wrt));
        $in = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))] + $P->values;
        $want = array_map('flat', Skein\internal\reference()->compute($g, $in));
        $alone = array_fill(0, count($want), 0.0);   /* per output: the largest difference of one device on its own (its kernels' numerics) */
        foreach ($T as $t) {
            $one = new Skein\Project(prefer: 'accuracy', backend: 'ggml', options: ['device' => explode(':', $t, 2)[1]]);
            foreach (array_map('host_flat', $one->compute($g, $in)) as $k => $got) $alone[$k] = max($alone[$k], rel_diff($got, $want[$k]));
        }
        foreach (split_placements($T) as $what => $o) {
            $p = new Skein\Project(prefer: 'accuracy', backend: 'auto', options: $o);
            $stages = $p->placement($g, $in)['stages'];
            check(count($stages) >= 6 && count(array_unique(array_column($stages, 'target'))) === 3, "$name, $what: " . count($stages) . ' stages');
            foreach (array_map('host_flat', $p->compute($g, $in)) as $k => $got) {
                $r = rel_diff($got, $want[$k]);
                check($r <= 2 * $alone[$k] + 1e-4, "$name, $what, output $k: off by $r of the largest (one device alone: {$alone[$k]})");
            }
        }
    }
});

t('split: a decode with its KV cache (and Qwen3.5\'s recurrent state) split over two GPUs and the CPU, prompt in chunks of 4: the reference\'s greedy tokens, logits within 3e-3', function () {
    if (!($T = split_targets())) { echo "     (skipped: needs two GPUs and the CPU in the ggml plugin)\n"; return; }
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        $prompt = [5, 17, 3, 42, 8, 99, 1, 23, 7];
        $pr = new Skein\Project(array_values($T), prefer: 'accuracy');   // (the project's devices: where a placement may go)
        $run = function (array $o) use ($dir, $prompt, $pr) {
            $g = new Skein\models\Generator(load($dir, project: $pr), 32, $o + ['prefillChunk' => 4]);
            $toks = iterator_to_array($g->generate($prompt, 8), false);
            $g->reset();
            $g->feed($prompt);
            $g->step($toks[0], true);
            return [$toks, host_flat($g->logits())];
        };
        [$want, $wl] = $run(['backend' => 'reference']);
        foreach (split_placements($T) as $what => $o) {
            [$toks, $l] = $run(['backend' => 'auto'] + $o);
            check($toks === $want, "$name, $what: tokens " . json_encode($toks) . ' want ' . json_encode($want));
            check(($r = rel_diff($l, $wl)) < 3e-3, "$name, $what: logits off by $r");
        }
    }
});

t('split: slot pools batched across a split (3 slots, 5 concurrent sequences, dynamic batching) give each sequence\'s tokens alone', function () {
    if (!($T = split_targets())) { echo "     (skipped: needs two GPUs and the CPU in the ggml plugin)\n"; return; }
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $prompts = array_map(fn($k) => [1 + $k, 5 + 2 * $k, 9, 3 + $k], range(0, 4));
    $solo = new Skein\models\Generator(load($dir, project: P()), 32, ['backend' => 'reference']);
    $pr = new Skein\Project(array_values($T), prefer: 'accuracy');   // (the project's devices: where a placement may go)
    $want = [];
    foreach ($prompts as $k => $p) { $solo->reset(); $want[$k] = iterator_to_array($solo->generate($p, 6), false); }
    $o = array_values(split_placements($T))[0];
    $m = load($dir, project: $pr, slots: 3, settings: ['prefer' => 'speed']);
    $g = new Skein\models\Generator($m, 32, ['backend' => 'auto'] + $o);
    [$res] = run_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate($prompts[$k], 6), false), range(0, 4)));
    check($res === $want, 'tokens ' . json_encode($res) . ' want ' . json_encode($want));
});

t('split: training llama-tiny (AdamW with weight decay, clipping, warmup + cosine; SGD with Nesterov momentum) on each ggml device and cut over two GPUs and the CPU: every run converges to the reference\'s loss (within 5% of the first loss)', function () {
    if (!($T = split_targets())) { echo "     (skipped: needs two GPUs and the CPU in the ggml plugin)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $tok = [5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23];
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $train = function (string $backend, array $o, bool $sgd) use ($dir, $data) {
        $P = new Parameters($dir);
        $m = load($dir, weights: $P);
        $loss = new CrossEntropy(new Slice($m->forward(16)->outputs['logits'], [[0, 15]]), new Input('targets', DType::Int64, [15]));
        if ($sgd) { $opt = new SGD(0.5, momentum: 0.9, weightDecay: 1e-4, nesterov: true, clipNorm: 1.0); $s = Schedule::constant(0.5); }
        else { $opt = new AdamW(1e-2, weightDecay: 1e-2, clipNorm: 1.0); $s = Schedule::warmupCosine(1e-2, 3, 30, 1e-3); }
        $opt->project = new Skein\Project(prefer: 'accuracy', backend: $backend, options: $o);
        $g = $opt->graph($loss, $P->inputs);
        $vals = $P->values; $st = $opt->state($vals);
        $l = [];
        for ($k = 0; $k < 30; $k++) { $opt->lr = $s->lr($k); $l[] = $opt->step($g, $vals, $st, $k + 1, $data)->value; }
        return $l;
    };
    $runs = [];
    foreach ($T as $t) $runs[$t] = ['ggml', ['device' => explode(':', $t, 2)[1]]];
    foreach (split_placements($T) as $what => $o) $runs[$what] = ['auto', $o];
    foreach ([false, true] as $sgd) {
        $ref = $train('reference', [], $sgd);
        $opt = $sgd ? 'SGD' : 'AdamW';
        check(end($ref) < 0.3 * $ref[0], "$opt reference: " . json_encode(array_map(fn($x) => round($x, 3), $ref)));
        foreach ($runs as $what => [$b, $o]) {
            $l = $train($b, $o, $sgd);
            check(abs($l[0] - $ref[0]) < 1e-3 * $ref[0] && abs(end($l) - end($ref)) < 0.05 * $ref[0], "$opt, $what: " . round($l[0], 4) . ' -> ' . round(end($l), 4) . ', the reference ' . round($ref[0], 4) . ' -> ' . round(end($ref), 4));
        }
    }
});

t('split: a training step whose fast GPU cannot also hold the Adam state (memory caps on both GPUs): the state and the Float32 weights are kept on the CPU and updated there, the products stay on the GPU; the weights after 6 steps equal those of program-order stages, and the plan estimates a step no slower', function () {
    if (!($T = split_targets())) { echo "     (skipped: needs two GPUs and the CPU in the ggml plugin)\n"; return; }
    [$L, $N, $R] = [8, 1024, 4096];   // 8 layers of 1024 x 1024 (Float32 weights used as Float16), 4096 tokens
    mt_srand(1);
    $rnd = function (array $shape, float $s) {   /* (packed in pieces: the test harness runs with PHP's default memory limit) */
        $b = '';
        for ($left = array_product($shape); $left > 0; $left -= 65536) { $v = []; for ($i = min(65536, $left); $i > 0; $i--) $v[] = (mt_rand() / mt_getrandmax() - 0.5) * $s; $b .= pack('g*', ...$v); }
        return Buffers\Buffer::fromString($b)->view(DType::Float32, $shape);
    };
    $h = $x = new Input('x', DType::Float32, [$R, $N]);
    $ws = [];
    for ($i = 0; $i < $L; $i++) { $ws["w$i"] = new Input("w$i", DType::Float32, [$N, $N]); $h = new Tanh(new Cast(new MatMul(new Cast($h, DType::Float16), new Cast($ws["w$i"], DType::Float16)), DType::Float32)); }
    $loss = new Sum($h * $h) * (1.0 / ($R * $N));
    $gr = Skein\grad($loss, $ws);
    $out = ['loss' => $loss];
    $step = new Input('t', DType::Float32, []);
    foreach ($ws as $n => $w) {
        $u = new \Skein\Adamw($w, $gr[$n], new Input("m.$n", DType::Float32, [$N, $N]), new Input("v.$n", DType::Float32, [$N, $N]), $step, 1e-3);
        [$out[$n], $out["m.$n"], $out["v.$n"]] = [$u->p, $u->m, $u->v];
    }
    $g = new Graph($out);
    $wsn = array_keys($ws);
    $vals = ['x' => $rnd([$R, $N], 2.0)];
    foreach ($ws as $n => $_) { $vals[$n] = $rnd([$N, $N], 2.0 / sqrt($N)); $vals["m.$n"] = Buffers\Buffer::fromString(str_repeat("\0", $N * $N * 4))->view(DType::Float32, [$N, $N]); $vals["v.$n"] = $vals["m.$n"]; }
    /* the caps: the fast GPU holds the step's work (its activations, and what its backend keeps for itself: the plan's workspace, the same
     * every time) but not the state as well; the other GPU too little for the work */
    $t1 = $vals + ['t' => F([1.0], [])];
    $one = new Skein\Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => [$T['a']]]);
    $one->compute($g, $t1);
    $s1 = $one->placement($g, $t1)['stages'][0];
    // (cleanup 4) what the backend keeps for itself as it is after the run: the stage's fixed part and temporaries, measured (its "workspace" is
    // the figure its plan was made with, before the run grew the temporaries), as a cap counts them
    $caps = [$T['a'] => (int)(($s1['fixed'] ?? 0) + ($s1['temporaries'] ?? 0) + $s1['activations'] + max(0, $s1['temporary_guess'] - $s1['temporary']) + 64 * 2**20),   /* (memory round: a cap is checked against the guess of a graph that has not run: the guess, not the measure the first plan now has) */
        $T['b'] => 256 * 2**20, $T['c'] => '16G'];
    $run = function (bool $apart) use ($g, $caps, $vals, $wsn) {
        $gp = new Skein\Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => $caps, 'keep_apart' => $apart]);
        $v = $vals; $ts = [];
        for ($s = 1; $s <= 6; $s++) {
            $v['t'] = F([(float)$s], []);
            $t0 = microtime(true);
            $r = $gp->compute($g, $v);
            $ts[] = microtime(true) - $t0;
            $r = array_is_list($r) ? array_combine(array_keys($g->outputs), $r) : $r;
            foreach ($wsn as $n) foreach ([$n, "m.$n", "v.$n"] as $k) $v[$k] = $r[$k]->to(Buffers\CpuDevice::get());
        }
        sort($ts);
        return [$v, $ts[2], $gp->placement($g, $v)];
    };
    [$va, $ta, $pa] = $run(true);
    [$vb, $tb, $pb] = $run(false);
    echo '     ', implode("\n     ", $pa['explain']), sprintf("\n     a step: %.1f ms (estimated %.1f ms), with program-order stages only: %.1f ms (estimated %.1f ms)\n", $ta * 1e3, $pa['seconds'] * 1e3, $tb * 1e3, $pb['seconds'] * 1e3);
    check(count($pa['kept_apart']) > 0, 'nothing kept apart: ' . implode(' ', $pa['explain']) . ' caps ' . json_encode($caps) . ', stages ' . json_encode(array_map(fn($s) => [$s['target'], $s['workspace'], $s['available'], $s['weights'] + $s['state'] + $s['activations']], $pa['stages'])));
    foreach ($wsn as $n) {   /* (compared on the host, 1e-5 of the largest weight) */
        $d = P()->compute(new Max(new Abs($va[$n] - $vb[$n])))->value; $m = P()->compute(new Max(new Abs($vb[$n])))->value;
        check($d <= 1e-5 * $m, "$n after 6 steps: differs by $d (largest $m)");
    }
    // (the plan's own estimate, not the clock: a measured step depends on what else the machine does; the times above are for reading)
    check($pa['seconds'] <= $pb['seconds'] * (1 + 1e-9), sprintf('the plan estimates a step slower with values kept apart: %.2f ms against %.2f ms', $pa['seconds'] * 1e3, $pb['seconds'] * 1e3));
    /* the speeds the plan assumed were measured (no profile here); the host link of a GPU through a Float32 tensor: the probe measured it with a
     * UInt8 tensor, which ggml holds as Float32, and timed the conversion (0.08 GB/s on a PCIe 4 card) */
    $sp = $pa['speeds'][$T['a']];
    check($sp['source'] !== 'defaults' && $sp['link_gbps'] > 0.3 && $sp['f16_gflops'] > 0, 'speeds of ' . $T['a'] . ': ' . json_encode($sp));
});
