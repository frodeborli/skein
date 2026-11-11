<?php
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\train\{AdamW, Parameters};
use function Skein\{cross_entropy, grad, softmax};
use function Skein\models\load;

t('cross_entropy (the named operation): -log_softmax at the targets, the mean; its gradient is (softmax - one-hot) / N; stable for large logits', function () {
    $x = F([1, 2, 3, 0, 0, 1000], [2, 3]);
    $t = I([2, 0]);
    $ls = [log(exp(3) / (exp(1) + exp(2) + exp(3))), -1000 - log(2 + exp(-1000))];
    close(flat(cross_entropy($x, $t)), [(-$ls[0] + 1000.0) / 2], 1e-5);
    $in = new Input('x', DType::Float32, [2, 3]);
    $g = flat(grad(cross_entropy($in, $t), [$in])[0]->compute(['x' => $x]));
    $sm = flat(softmax($x));
    close($g, [$sm[0] / 2, $sm[1] / 2, ($sm[2] - 1) / 2, ($sm[3] - 1) / 2, $sm[4] / 2, $sm[5] / 2], 1e-6);
});

t('models: forward() gives the logits of every token without caches (causal attention); its rows are transformers\' logits (llama-tiny, qwen3_5-tiny)', function () {
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        $exp = json_decode(file_get_contents("$dir/expected.json"), true);
        $m = load($dir);
        $n = count($exp['tokens']);
        $g = $m->forward($n);
        check(array_keys($g->inputs) === ['tokens'], "$name: inputs " . json_encode(array_keys($g->inputs)));
        $l = $g->compute(['tokens' => I($exp['tokens'])], 'logits')[0];
        check($l->shape->toArray() === [$n, 128], 'shape ' . json_encode($l->shape->toArray()));
        close(array_slice(flat($l), ($n - 1) * 128), $exp['last_logits'], 2e-4, "$name last logits");
        close(array_slice(flat($l), 0, 128), $exp['first_logits'], 2e-4, "$name first logits");
    }
});

t('models: forward($t, $batch) (Llama): the batch\'s rows are each sequence\'s own forward(); cross_entropy of [B, T, V] against [B, T] is the mean over every token', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $m = load($dir);
    $seqs = [[5, 17, 3, 42, 8], [99, 1, 23, 7, 64]];
    $l = $m->forward(5, 2)->compute(['tokens' => I(array_merge(...$seqs), [2, 5])], 'logits')[0];
    check($l->shape->toArray() === [2, 5, 128], 'shape ' . json_encode($l->shape->toArray()));
    $all = flat($l);
    foreach ($seqs as $b => $s) close(array_slice($all, $b * 5 * 128, 5 * 128), flat($m->forward(5)->compute(['tokens' => I($s)], 'logits')[0]), 1e-5, "row $b");
    $tg = [[17, 3, 42, 8, 1], [1, 23, 7, 64, 2]];
    $ce = flat(cross_entropy($l, I(array_merge(...$tg), [2, 5])))[0];
    $each = array_map(fn($b) => flat(cross_entropy(Skein\reshape(Skein\slice($l, [[$b, $b + 1]]), [5, 128]), I($tg[$b])))[0], [0, 1]);
    close([$ce], [($each[0] + $each[1]) / 2], 1e-5, 'the mean over the batch');
});

t('train: Parameters + AdamW on llama-tiny, 10 steps: the loss falls; the parameters and moments updated in place', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $P = new Parameters($dir);
    $m = load($dir, weights: $P);
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $loss = cross_entropy(Skein\slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
    $opt = new AdamW(1e-2);
    $g = $opt->graph($loss, $P->inputs)->withBackend('reference');
    check(count($P->inputs) === 11, count($P->inputs) . ' parameters (the layers\' stacked: 9 + 2)');
    $vals = $P->values; $st = $opt->state($vals);
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $l = []; $before = flat($vals['model.norm.weight']);
    for ($s = 1; $s <= 10; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
    check($l[9] < 0.5 * $l[0], 'loss ' . json_encode($l));
    check(flat($vals['model.norm.weight']) !== $before && $vals['model.norm.weight'] === $P->values['model.norm.weight'], 'the parameters updated in place');
    $opt->lr = 1e-3; $opt->beta2 = 0.99;   /* a schedule: the hyperparameters are inputs, the one plan runs on */
    $opt->step($g, $vals, $st, 11, $data);
    $pl = $g->stats()['plans'];
    check(count($pl) === 1 && $pl[0]['runs'] >= 11, 'one plan for every step (runs: a plan is shared by graphs of its structure): ' . json_encode(array_map(fn($p) => [$p['outputs'] === null, $p['runs']], $pl)));
});

t('train: the layers as a scan (CausalLM::$scanLayers), and with activation checkpointing ($checkpointLayers): the same losses step by step as the layers unrolled', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $runs = [];
    foreach ([false, true, 'checkpoint'] as $scan) {
        $P = new Parameters($dir);
        $m = load($dir, weights: $P);
        $m->scanLayers = $scan === true;
        $m->checkpointLayers = $scan === 'checkpoint';
        $loss = cross_entropy(Skein\slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $opt = new AdamW(1e-2);
        $g = $opt->graph($loss, $P->inputs)->withBackend('reference');
        $vals = $P->values; $st = $opt->state($vals);
        $l = [];
        for ($s = 1; $s <= 4; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
        $runs[] = $l;
    }
    close($runs[1], $runs[0], 1e-6, 'losses');
    close($runs[2], $runs[0], 1e-6, 'losses with activation checkpointing');
});

t('train: Lora on llama-tiny: B = 0 leaves the model as it is; trained adapters change it, and merged() into the weights gives the adapted logits', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $m = load($dir);
    foreach ([false, true] as $stack) {
    $m->adapter = null;
    $lora = new Skein\train\Lora($m->weights, ['q_proj', 'v_proj'], 4, 8.0, $stack);
    check(count($lora->inputs) === ($stack ? 4 : 8), count($lora->inputs) . ' adapter inputs' . ($stack ? ' (the layers\' stacked)' : ''));
    mt_srand(3);
    $r = fn(array $s, float $sc) => F(array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * $sc, range(1, array_product($s))), $s);
    foreach ($lora->inputs as $name => $in) $lora->values[$name] = str_ends_with($name, '.A') ? $r($in->shape->toArray(), 0.5) : F(array_fill(0, array_product($in->shape->toArray()), 0.0), $in->shape->toArray());
    $tok = [5, 17, 3, 42];
    $data = ['tokens' => I($tok)];
    $plain = flat($m->forward(4)->compute($data, 'logits')[0]);
    $m->adapter = $lora;
    close(flat($m->forward(4)->compute($lora->values + $data, 'logits')[0]), $plain, 1e-6, 'B = 0');
    foreach ($lora->inputs as $name => $in) if (str_ends_with($name, '.B')) $lora->values[$name] = $r($in->shape->toArray(), 0.5);
    $adapted = flat($m->forward(4)->compute($lora->values + $data, 'logits')[0]);
    check(\abs($adapted[0] - $plain[0]) > 1e-4, 'the adapter changes the logits');
    $merged = new Skein\models\Llama($m->weights->withTensors($lora->merged($lora->values)), Skein\models\config($dir));
    close(flat($merged->forward(4)->compute($data, 'logits')[0]), $adapted, 1e-4, 'merged');
    $m->scanLayers = true;   /* the layers as a scan: the same logits */
    close(flat($m->forward(4)->compute($lora->values + $data, 'logits')[0]), $adapted, 1e-6, 'scan');
    $m->scanLayers = false;
    }
});

t('models: Llama 3 rotary scaling from config.json (rope_scaling llama3): the divisors of transformers\' _compute_llama3_parameters', function () {
    $f = flat(Skein\models\llama3_freq_factors(64, 500000.0, ['factor' => 32.0, 'low_freq_factor' => 1.0, 'high_freq_factor' => 4.0, 'original_max_position_embeddings' => 8192]));
    check(count($f) === 32, count($f) . ' factors');
    close([$f[0], $f[31]], [1.0, 32.0], 1e-6, 'short wavelengths kept, long ones divided by 32');
    $inv = 1 / 500000 ** (32 / 64); $wl = 2 * M_PI / $inv; $sm = (8192 / $wl - 1) / 3;   /* (a wavelength between 2048 and 8192) */
    close([$f[16]], [$inv / ((1 - $sm) * $inv / 32 + $sm * $inv)], 1e-5, 'blended');
});
