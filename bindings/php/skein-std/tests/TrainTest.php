<?php // SPDX-License-Identifier: MIT OR Apache-2.0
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
    for ($s = 1; $s <= 10; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data)->value;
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
        for ($s = 1; $s <= 4; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data)->value;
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
        for ($s = 1; $s <= 3; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data)->value;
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
    for ($s = 1; $s <= $steps; $s++) $l[] = $opt->step($g, $values, $st, $s, $data)->value;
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

t('train: training_precision() under prefer \'speed\' picks by the measured speed and support of a target\'s products, never by its name: half precision unless Float32 is 2.5 times as fast (a Pascal card\'s Float16, simulated); a close measurement is half precision; BFloat16 unless it runs under half of Float16\'s speed, else Float16 with a loss scaler; \'balance\' and \'accuracy\' train in Float32 without measuring', function () {
    $pick = fn(array $s, string $prefer = 'speed') => Skein\train\training_precision('reference', [], $s, prefer: $prefer);
    check($pick(['Float32' => 6000.0, 'Float16' => 95.0, 'BFloat16' => null])['dtype'] === DType::Float32, 'slow Float16 (1/64 rate), no BFloat16: Float32');
    check($pick(['Float32' => 10000.0, 'Float16' => 3900.0, 'BFloat16' => 3800.0])['dtype'] === DType::Float32, 'Float32 2.56x as fast: Float32');
    $p = $pick(['Float32' => 10000.0, 'Float16' => 4500.0, 'BFloat16' => null]);
    check($p['dtype'] === DType::Float16 && $p['loss_scaler'] instanceof Skein\train\LossScaler, 'Float32 2.2x as fast (close): half precision, Float16 with loss scaling');
    check($pick(['Float32' => 25000.0, 'Float16' => 21600.0, 'BFloat16' => 18200.0])['dtype'] === DType::BFloat16, 'a 3090 with TF32 products (Float32 a little faster, BFloat16 0.84x Float16): BFloat16');
    $p = $pick(['Float32' => 14000.0, 'Float16' => 60000.0, 'BFloat16' => null]);
    check($p['dtype'] === DType::Float16 && $p['loss_scaler'] instanceof Skein\train\LossScaler, 'fast Float16, no BFloat16: Float16 with loss scaling');
    $p = $pick(['Float32' => 33000.0, 'Float16' => 28400.0, 'BFloat16' => 1760.0]);
    check($p['dtype'] === DType::Float16 && $p['loss_scaler'] instanceof Skein\train\LossScaler, 'slow BFloat16 (a Vulkan device): Float16 with loss scaling');
    $p = $pick(['Float32' => 30000.0, 'Float16' => 120000.0, 'BFloat16' => 118000.0]);
    check($p['dtype'] === DType::BFloat16 && $p['loss_scaler'] === null, 'fast BFloat16: BFloat16, no loss scaling');
    check(Skein\train\precision_choice(['Float32' => 10000.0, 'Float16' => 4500.0, 'BFloat16' => null])['close'] && !Skein\train\precision_choice(['Float32' => 14000.0, 'Float16' => 60000.0, 'BFloat16' => null])['close'], 'close and clear measurements told apart (a close one is measured longer)');
    foreach (['balance', 'accuracy'] as $pr) {
        $p = $pick(['Float32' => 1000.0, 'Float16' => 100000.0, 'BFloat16' => 100000.0], $pr);
        check($p['dtype'] === DType::Float32 && $p['speeds'] === null && $p['source'] === "prefer '$pr'", "$pr: Float32 whatever the speeds");
    }
    $m = Skein\train\product_speeds('reference');
    check($m['Float32'] > 0 && array_keys($m) === ['Float32', 'Float16', 'BFloat16'], 'measured on the reference backend: ' . json_encode($m));
});

t('train: training_precision() measured twice on a GPU, once with every CPU core busy, chooses the same', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: no ggml GPU)\n"; return; }
    $quiet = Skein\train\training_precision('ggml', ['device' => $gpu[0]], cache: '');
    $busy = [];
    $n = (int)trim((string)shell_exec('nproc')) ?: 8;
    for ($i = 0; $i < $n; $i++) $busy[] = proc_open([PHP_BINARY, '-n', '-r', '$t = microtime(true); while (microtime(true) - $t < 60) {}'], [], $pipes);
    try {
        $loaded = Skein\train\training_precision('ggml', ['device' => $gpu[0]], cache: '');
    } finally {
        foreach ($busy as $p) { proc_terminate($p); proc_close($p); }
    }
    $r = fn($x) => json_encode(array_map(fn($v) => $v === null ? null : round($v / $x['speeds']['Float32'], 2), $x['speeds']));
    check($quiet['dtype'] === $loaded['dtype'], "$gpu[0]: quiet {$quiet['dtype']->name} ({$quiet['source']}) {$r($quiet)}, $n cores busy {$loaded['dtype']->name} ({$loaded['source']}) {$r($loaded)}");
});

t('train: training_precision() is the same on every run on a machine: the first measures and keeps the speeds in the cache by the device\'s identity (target, physical id, memory, driver, plugin, Skein\'s version), later runs reuse them; an entry of another device or driver is not used', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu device)\n"; return; }
    $f = sys_get_temp_dir() . '/skein-precision-' . getmypid() . '.json';
    @unlink($f);
    try {
        $a = Skein\train\training_precision('ggml', ['device' => 'ggml-cpu:0'], cache: $f);
        $b = Skein\train\training_precision('ggml', ['device' => 'ggml-cpu:0'], cache: $f);
        check($a['source'] === 'measured' && $b['source'] === 'cached', "first $a[source], then $b[source]");
        check($a['dtype'] === $b['dtype'] && $a['speeds'] === $b['speeds'] && $a['device'] === $b['device'], 'the same choice: ' . $a['dtype']->name . ' ' . json_encode($a['speeds']));
        [$id, $info] = Skein\models\Tune::device('ggml:ggml-cpu:0');
        check($a['device'] === "$id|skein-" . phpversion('skein'), 'keyed by the device and Skein\'s version');
        /* entries of the same target on another physical device, another driver and another Skein version: none is used */
        $bf = ['Float32' => 1.0, 'Float16' => 1.0, 'BFloat16' => 100.0];
        $other = [];
        foreach ([['physical_id' => 'other-card'], ['driver' => 'nvidia-1'], []] as $k => $change) {
            $d = array_replace($info, $change);
            $oid = substr(md5(json_encode($d)), 0, 16) . '|skein-' . ($change ? phpversion('skein') : '0.0.0-other');
            $other[$oid] = ['target' => 'ggml:ggml-cpu:0', 'speeds' => $bf];
        }
        file_put_contents($f, json_encode(['format' => 1, 'devices' => [], 'measurements' => [], 'models' => [], 'precision' => $other]));
        $c = Skein\train\training_precision('ggml', ['device' => 'ggml-cpu:0'], cache: $f);   // (not measured again: this process's first measurement, kept in the file again)
        check($c['source'] === 'measured earlier in this process' && $c['speeds'] === $a['speeds'], "another device's, driver's or version's entry: $c[source], " . json_encode($c['speeds']));
        /* the device's own entry is used as it is (here one that says BFloat16) */
        $data = json_decode(file_get_contents($f), true);
        $data['precision'][$a['device']]['speeds'] = $bf;
        file_put_contents($f, json_encode($data));
        $d = Skein\train\training_precision('ggml', ['device' => 'ggml-cpu:0'], cache: $f);
        check($d['source'] === 'cached' && $d['dtype'] === DType::BFloat16, "its own entry: $d[source], " . $d['dtype']->name);
        $e = Skein\train\training_precision('ggml', ['device' => 'ggml-cpu:0'], cache: '');
        check($e['source'] === 'measured earlier in this process' && $e['dtype'] === $a['dtype'], "no cache: $e[source]");
        /* a Trainer says which in placement()'s explanation */
        putenv("SKEIN_TUNE=$f");
        $t = new Skein\train\Trainer(load(__DIR__ . '/data/llama-tiny'), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), devices: ['ggml:ggml-cpu:0' => '4G'], project: P(), settings: ['prefer' => 'speed']);   // (the tests' project prefers accuracy)   // (a map: a placement, which placement() explains)
        $t->step(Skein\text\next_token_batch([5, 17, 3, 42, 8]));
        $why = array_values(array_filter($t->placement()['explain'], fn($l) => str_starts_with($l, 'Training precision')));
        check($t->precision === DType::BFloat16 && count($why) === 1 && str_contains($why[0], 'cached'), json_encode($why));
    } finally {
        putenv('SKEIN_TUNE');
        @unlink($f); @unlink("$f.lock");
    }
});

t('train: training_precision() decides once per device under measurement noise (widen round 9): with SKEIN_PRECISION_NOISE (each measured speed scaled at random by 1/8 .. 8) every later call in the process and every run with the cache gives the first decision; before, a call without a cache or without the device\'s entry measured again, and on a loaded host (load average 12) chose another dtype', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu device)\n"; return; }
    $code = 'require ' . var_export(dirname(__DIR__) . '/vendor/autoload.php', true) . '; mt_srand((int)$argv[2]); $out = [];'
        . ' foreach ([$argv[1], "", $argv[1], ""] as $c) { $r = Skein\train\training_precision("ggml", ["device" => "ggml-cpu:0"], cache: $c); $out[] = $r["dtype"]->name . " " . json_encode($r["speeds"]); }'
        . ' echo json_encode(array_values(array_unique($out))), "\n";';
    $cmd = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
        : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (this process's -n, -d extension=..., for the children)
    $args = [];
    for ($i = 1; $i < count($cmd) && !str_ends_with($cmd[$i], '.php'); $i++) $args[] = $cmd[$i];
    $f = sys_get_temp_dir() . '/skein-precision-noise-' . getmypid() . '.json';
    @unlink($f);
    try {
        $runs = [];
        foreach ([1, 2, 3] as $seed) {   // three processes, each its own noise: the first measures, the others read the cache; within each, one decision
            $p = proc_open([PHP_BINARY, ...$args, '-r', $code, $f, (string)$seed], [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, ['SKEIN_PRECISION_NOISE' => '1'] + getenv());
            $runs[] = trim(stream_get_contents($pipes[1]) . stream_get_contents($pipes[2]));
            proc_close($p);
        }
        check(count(array_unique($runs)) === 1 && count(json_decode($runs[0], true) ?? []) === 1, 'one decision in every call and run: ' . implode(' / ', $runs));
    } finally {
        @unlink($f); @unlink("$f.lock");
    }
});

t('train: SGD (momentum, dampening, Nesterov), Lion, RMSprop and Adagrad run on the ggml devices as on the reference backend (their scalar arithmetic was Float64, which ggml holds only where it is cast: they were refused)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ([fn() => new SGD(0.3, momentum: 0.9, dampening: 0.1, weightDecay: 1e-4), fn() => new SGD(0.3, momentum: 0.9, nesterov: true), fn() => new Skein\train\Lion(1e-3, weightDecay: 0.1),
        fn() => new Skein\train\RMSprop(1e-2, weightDecay: 1e-4, momentum: 0.5, centered: true), fn() => new Skein\train\Adagrad(0.1, 0.01, 1e-4, 0.1)] as $k => $make) {
        $want = tiny_train($make(), 5);
        foreach (Skein\backends()['ggml'] as $d) {
            $got = tiny_train($make(), 5, backend: 'ggml', options: ['device' => $d]);
            close($got, $want, 5e-3, "optimizer $k on $d");
        }
    }
});
