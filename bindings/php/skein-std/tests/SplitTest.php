<?php
/* One model split over several devices (ggml-cuda, ggml-vulkan and ggml-cpu in one placement): the results equal one device's within the
 * numerics of the devices (bit-identity is expected within one device only), for the forward pass, gradients, training steps, a decode with
 * its KV cache split over the devices, and slot pools batched across them. The splits are forced with pins (each kind of operation on its own
 * device), so the program is cut at many odd places: a hand-over between devices every few operations. */

use Buffers\DType;
use Skein\{Graph, Input};
use Skein\train\{AdamW, Parameters, SGD, Schedule};
use function Skein\models\load;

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
        $loss = Skein\cross_entropy(Skein\slice($logits, [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $wrt = array_slice($P->inputs, 0, 3, true) + array_slice($P->inputs, -2, 2, true);
        $g = new Graph(['logits' => $logits] + Skein\grad($loss, $wrt));
        $in = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))] + $P->values;
        $want = array_map('flat', $g->withBackend('reference')->compute($in));
        $alone = array_fill(0, count($want), 0.0);   /* per output: the largest difference of one device on its own (its kernels' numerics) */
        foreach ($T as $t) {
            $one = $g->withBackend('ggml', ['device' => explode(':', $t, 2)[1]]);
            foreach (array_map('host_flat', $one->compute($in)) as $k => $got) $alone[$k] = max($alone[$k], rel_diff($got, $want[$k]));
        }
        foreach (split_placements($T) as $what => $o) {
            $p = $g->withBackend('auto', $o);
            $stages = $p->placement($in)['stages'];
            check(count($stages) >= 6 && count(array_unique(array_column($stages, 'target'))) === 3, "$name, $what: " . count($stages) . ' stages');
            foreach (array_map('host_flat', $p->compute($in)) as $k => $got) {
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
        $run = function (array $o) use ($dir, $prompt) {
            $g = new Skein\models\Generator(load($dir), 32, $o + ['prefillChunk' => 4]);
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
    $solo = new Skein\models\Generator(load($dir), 32, ['backend' => 'reference']);
    $want = [];
    foreach ($prompts as $k => $p) { $solo->reset(); $want[$k] = iterator_to_array($solo->generate($p, 6), false); }
    $o = array_values(split_placements($T))[0];
    $m = load($dir);
    $m->config(['slots' => 3, 'priority' => 'fastest']);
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
        $loss = Skein\cross_entropy(Skein\slice($m->forward(16)->outputs['logits'], [[0, 15]]), new Input('targets', DType::Int64, [15]));
        if ($sgd) { $opt = new SGD(0.5, momentum: 0.9, weightDecay: 1e-4, nesterov: true, clipNorm: 1.0); $s = Schedule::constant(0.5); }
        else { $opt = new AdamW(1e-2, weightDecay: 1e-2, clipNorm: 1.0); $s = Schedule::warmupCosine(1e-2, 3, 30, 0.1); }
        $g = $opt->graph($loss, $P->inputs)->withBackend($backend, $o);
        $vals = $P->values; $st = $opt->state($vals);
        $l = [];
        for ($k = 0; $k < 30; $k++) { $opt->lr = $s->lr($k); $l[] = $opt->step($g, $vals, $st, $k + 1, $data); }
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
