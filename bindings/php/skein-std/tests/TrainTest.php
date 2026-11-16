<?php
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\train\{AdamW, Parameters, SGD};
use function Skein\grad;
use function Skein\models\load;
use Skein\{CrossEntropy, Reshape, Slice, Softmax};

t('cross_entropy (the named operation): -log_softmax at the targets, the mean; its gradient is (softmax - one-hot) / N; stable for large logits', function () {
    $x = F([1, 2, 3, 0, 0, 1000], [2, 3]);
    $t = I([2, 0]);
    $ls = [log(exp(3) / (exp(1) + exp(2) + exp(3))), -1000 - log(2 + exp(-1000))];
    close(flat(new CrossEntropy($x, $t)), [(-$ls[0] + 1000.0) / 2], 1e-5);
    $in = new Input('x', DType::Float32, [2, 3]);
    $g = flat(P()->compute(grad(new CrossEntropy($in, $t), [$in])[0], ['x' => $x]));
    $sm = flat(new Softmax($x));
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
        $l = P()->compute($g, ['tokens' => I($exp['tokens'])], 'logits')[0];
        check($l->shape->toArray() === [$n, 128], 'shape ' . json_encode($l->shape->toArray()));
        close(array_slice(flat($l), ($n - 1) * 128), $exp['last_logits'], 2e-4, "$name last logits");
        close(array_slice(flat($l), 0, 128), $exp['first_logits'], 2e-4, "$name first logits");
    }
});

t('models: forward($t, $batch) (Llama): the batch\'s rows are each sequence\'s own forward(); cross_entropy of [B, T, V] against [B, T] is the mean over every token', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $m = load($dir);
    $seqs = [[5, 17, 3, 42, 8], [99, 1, 23, 7, 64]];
    $l = P()->compute($m->forward(5, 2), ['tokens' => I(array_merge(...$seqs), [2, 5])], 'logits')[0];
    check($l->shape->toArray() === [2, 5, 128], 'shape ' . json_encode($l->shape->toArray()));
    $all = flat($l);
    foreach ($seqs as $b => $s) close(array_slice($all, $b * 5 * 128, 5 * 128), flat(P()->compute($m->forward(5), ['tokens' => I($s)], 'logits')[0]), 1e-5, "row $b");
    $tg = [[17, 3, 42, 8, 1], [1, 23, 7, 64, 2]];
    $ce = flat(new CrossEntropy($l, I(array_merge(...$tg), [2, 5])))[0];
    $each = array_map(fn($b) => flat(new CrossEntropy(new Reshape(new Slice($l, [[$b, $b + 1]]), [5, 128]), I($tg[$b])))[0], [0, 1]);
    close([$ce], [($each[0] + $each[1]) / 2], 1e-5, 'the mean over the batch');
});

t('train: Parameters + AdamW on llama-tiny, 10 steps: the loss falls; the parameters and moments updated in place', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $P = new Parameters($dir);
    $m = load($dir, weights: $P);
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $loss = new CrossEntropy(new Slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
    $opt = new AdamW(1e-2);
    $opt->project = Skein\internal\reference();
        $g = $opt->graph($loss, $P->inputs);
    check(count($P->inputs) === 11, count($P->inputs) . ' parameters (the layers\' stacked: 9 + 2)');
    $vals = $P->values; $st = $opt->state($vals);
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $l = []; $before = flat($vals['model.norm.weight']);
    for ($s = 1; $s <= 10; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
    check($l[9] < 0.5 * $l[0], 'loss ' . json_encode($l));
    check(flat($vals['model.norm.weight']) !== $before && $vals['model.norm.weight'] === $P->values['model.norm.weight'], 'the parameters updated in place');
    $opt->lr = 1e-3; $opt->beta2 = 0.99;   /* a schedule: the hyperparameters are inputs, the one plan runs on */
    $opt->step($g, $vals, $st, 11, $data);
    $pl = $opt->project->stats($g)['plans'];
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
        $loss = new CrossEntropy(new Slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $opt = new AdamW(1e-2);
        $opt->project = Skein\internal\reference();
        $g = $opt->graph($loss, $P->inputs);
        $vals = $P->values; $st = $opt->state($vals);
        $l = [];
        for ($s = 1; $s <= 4; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
        $runs[] = $l;
    }
    close($runs[1], $runs[0], 1e-6, 'losses');
    close($runs[2], $runs[0], 1e-6, 'losses with activation checkpointing');
});

t('train: activation checkpointing of each layer of qwen3_5-tiny (its layers differ: Skein\checkpoint() per layer): the same losses and gradients as without', function () {
    $dir = __DIR__ . '/data/qwen3_5-tiny';
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $runs = []; $nodes = [];
    foreach ([false, true] as $ck) {
        $P = new Parameters($dir);
        $m = load($dir, weights: $P);
        $m->checkpointLayers = $ck;
        $loss = new CrossEntropy(new Slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $opt = new AdamW(1e-2);
        $opt->project = Skein\internal\reference();
        $g = $opt->graph($loss, $P->inputs);
        $vals = $P->values; $st = $opt->state($vals);
        $l = [];
        for ($s = 1; $s <= 3; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
        $runs[] = $l;
        $nodes[] = $opt->project->stats($g)['steps'] ?? 0;
    }
    close($runs[1], $runs[0], 1e-6, 'losses with activation checkpointing');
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
    $plain = flat(P()->compute($m->forward(4), $data, 'logits')[0]);
    $m->adapter = $lora;
    close(flat(P()->compute($m->forward(4), $lora->values + $data, 'logits')[0]), $plain, 1e-6, 'B = 0');
    foreach ($lora->inputs as $name => $in) if (str_ends_with($name, '.B')) $lora->values[$name] = $r($in->shape->toArray(), 0.5);
    $adapted = flat(P()->compute($m->forward(4), $lora->values + $data, 'logits')[0]);
    check(\abs($adapted[0] - $plain[0]) > 1e-4, 'the adapter changes the logits');
    $merged = new Skein\models\Llama($m->weights->withTensors($lora->merged($lora->values)), Skein\models\internal\config($dir));
    close(flat(P()->compute($merged->forward(4), $data, 'logits')[0]), $adapted, 1e-4, 'merged');
    $m->scanLayers = true;   /* the layers as a scan: the same logits */
    close(flat(P()->compute($m->forward(4), $lora->values + $data, 'logits')[0]), $adapted, 1e-6, 'scan');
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

/** llama-tiny's training losses over $steps steps with $opt, the model computing in $dtype (master weights Float32 when narrower) */
function tiny_train(Skein\train\Optimizer $opt, int $steps, DType $dtype = DType::Float32, string $backend = 'reference', array $options = [], ?array &$values = null): array
{
    $dir = __DIR__ . '/data/llama-tiny';
    $P = new Parameters($dir);
    if ($dtype !== DType::Float32) $P->master = DType::Float32;
    $m = load($dir, $dtype, weights: $P);
    $tok = [5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23];
    $loss = new CrossEntropy(new Slice($m->forward(16)->outputs['logits'], [[0, 15]]), new Input('targets', DType::Int64, [15]));
    $opt->project = new Skein\Project(prefer: 'accuracy', backend: $backend, options: $options);
    $g = $opt->graph($loss, $P->inputs);
    $values = $P->values; $st = $opt->state($values);
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $l = [];
    for ($s = 1; $s <= $steps; $s++) $l[] = $opt->step($g, $values, $st, $s, $data);
    return $l;
}

t('train: mixed precision: Float32 master weights (Parameters::$master) with the model in BFloat16, and in Float16 with dynamic loss scaling: a step whose gradients overflow changes nothing and halves the scale; both converge as Float32 does', function () {
    $f32 = tiny_train(new AdamW(1e-2), 30);
    $bf = tiny_train(new AdamW(1e-2), 30, DType::BFloat16, values: $vb);
    check($vb['model.norm.weight']->dtype === DType::Float32, 'master weights in Float32');
    check(end($bf) < 0.3 * $bf[0] && end($f32) < 0.3 * $f32[0], 'BFloat16 ' . round(end($bf), 3) . ', Float32 ' . round(end($f32), 3));
    $opt = new AdamW(1e-2);
    $opt->lossScaler = new Skein\train\LossScaler(2.0 ** 30, interval: 1000);   /* (far too large: the first steps overflow Float16) */
    $l = tiny_train($opt, 3, DType::Float16, values: $v3);
    tiny_train(new AdamW(1e-2), 0, DType::Float16, values: $v0);   /* (the initial values) */
    check($opt->lossScaler->skipped === 3 && $opt->lossScaler->scale === 2.0 ** 27, 'skipped ' . $opt->lossScaler->skipped . ', scale ' . $opt->lossScaler->scale);
    check(flat($v3['model.norm.weight']) === flat($v0['model.norm.weight']), 'skipped steps leave the parameters');
    $opt = new AdamW(1e-2);
    $opt->lossScaler = new Skein\train\LossScaler(2.0 ** 20, interval: 5);
    $f16 = tiny_train($opt, 40, DType::Float16);
    check(end($f16) < 0.3 * $f16[0] && $opt->lossScaler->skipped < 10, 'Float16 ' . json_encode(array_map(fn($x) => round($x, 3), $f16)) . ', skipped ' . $opt->lossScaler->skipped);
});

t('train: training_precision() picks by the measured speed and support of a target\'s products, never by its name: BFloat16 when fast, else Float16 with a loss scaler, else Float32 (an older GPU with slow Float16 and no BFloat16, simulated)', function () {
    $pick = fn(array $s) => Skein\train\training_precision('reference', [], $s);
    check($pick(['Float32' => 6000.0, 'Float16' => 95.0, 'BFloat16' => null])['dtype'] === DType::Float32, 'slow Float16, no BFloat16: Float32');
    $p = $pick(['Float32' => 14000.0, 'Float16' => 60000.0, 'BFloat16' => null]);
    check($p['dtype'] === DType::Float16 && $p['loss_scaler'] instanceof Skein\train\LossScaler, 'fast Float16, no BFloat16: Float16 with loss scaling');
    $p = $pick(['Float32' => 30000.0, 'Float16' => 120000.0, 'BFloat16' => 118000.0]);
    check($p['dtype'] === DType::BFloat16 && $p['loss_scaler'] === null, 'fast BFloat16: BFloat16, no loss scaling');
    $m = Skein\train\product_speeds('reference');
    check($m['Float32'] > 0 && array_keys($m) === ['Float32', 'Float16', 'BFloat16'], 'measured on the reference backend: ' . json_encode($m));
});

t('train: SGD (momentum, dampening, Nesterov) and Lion run on the ggml devices as on the reference backend (their scalar arithmetic was Float64, which ggml holds only where it is cast: they were refused)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ([fn() => new SGD(0.3, momentum: 0.9, dampening: 0.1, weightDecay: 1e-4), fn() => new SGD(0.3, momentum: 0.9, nesterov: true), fn() => new Skein\train\Lion(1e-3, weightDecay: 0.1)] as $k => $make) {
        $want = tiny_train($make(), 5);
        foreach (Skein\backends()['ggml'] as $d) {
            $got = tiny_train($make(), 5, backend: 'ggml', options: ['device' => $d]);
            close($got, $want, 5e-3, "optimizer $k on $d");
        }
    }
});
