<?php
use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use Skein\nn\{Layer, Linear, Conv2d, BatchNorm2d, LayerNorm, GroupNorm, LSTM, GRU, TransformerBlock};
use Skein\train\{Model, Rng, SGD, Trainer};
use function Skein\{cross_entropy, concat, reshape, permute_dims, slice, take, layer_norm, log_softmax, take_along_axis, sum, mean, tanh, exp, silu, sqrt, sin, cos, cast, maximum};
use function Skein\nn\{linear, mlp, conv2d, batch_norm, group_norm, max_pool2d, avg_pool2d, upsample_nearest2d, transformer_block, lstm, gru, mse_loss, dropout};

/*
 * Model families end to end: each trains three SGD steps and runs not training after them, on every target (the reference backend, each kind of
 * ggml device, pjrt), against PyTorch (tests/tools/families_torch.py: the same initial values, batches, losses and outputs). Each family's model is
 * a function of its parameters, its batch and whether it trains: the Model a Trainer takes.
 */

function fam_ref(): array
{
    static $r = null;
    return $r ??= json_decode(file_get_contents(__DIR__ . '/data/families-torch.json'), true);
}

/** a tensor of the reference's JSON (floats as Float32) */
function fam_tensor(array $t): Tensor
{
    return match ($t['dtype']) {
        'int64' => Buffer::fromString(pack('q*', ...$t['data']))->view(DType::Int64, $t['shape']),
        'bool' => Buffer::fromString(pack('C*', ...$t['data']))->view(DType::Bool, $t['shape']),
        default => Buffer::fromString(pack('g*', ...$t['data']))->view(DType::Float32, $t['shape']),
    };
}

/** the targets: the reference backend, the first ggml device of each kind, pjrt when loaded: label => [backend, options] */
function fam_targets(): array
{
    $t = ['reference' => ['reference', []]];
    foreach (Skein\backends()['ggml'] ?? [] as $d) {
        $kind = explode(':', $d)[0];
        if ($kind !== 'ggml-rpc' && !isset($t[$kind])) $t[$kind] = ['ggml', ['device' => $d]];
    }
    if (!empty(Skein\backends()['pjrt'])) $t['pjrt'] = ['pjrt', []];
    return $t;
}

/** the families' models: name => fn(array $p, array $b, bool $training): outputs, 'loss' among them ('buffers': the new running statistics) */
function fam_models(): array
{
    $m = [];

    $m['mlp'] = function (array $p, array $b, bool $training): array {
        $y = mlp($b['x'], $p, 'relu');
        return ['y' => $y, 'loss' => mse_loss($y, $b['y'])];
    };

    $m['cnn'] = function (array $p, array $b, bool $training): array {
        $h = conv2d($b['x'], $p['conv1.weight'], $p['conv1.bias'], padding: 1);
        [$h, $mean, $var] = batch_norm($h, $p['bn1.running_mean'], $p['bn1.running_var'], $p['bn1.weight'], $p['bn1.bias'], $training);
        $h = max_pool2d(maximum($h, 0.0), 2);
        $h = conv2d($h, $p['conv2.weight'], $p['conv2.bias'], padding: 1);
        $h = avg_pool2d(maximum($h, 0.0), 4);                       // [N, 8, 1, 1]
        $scores = linear(reshape($h, [$h->shape[0], 8]), $p['fc.weight'], $p['fc.bias']);
        return ['scores' => $scores, 'loss' => cross_entropy($scores, $b['labels']),
            'buffers' => ['bn1.running_mean' => $mean, 'bn1.running_var' => $var]];
    };

    $m['vit'] = function (array $p, array $b, bool $training): array {
        $n = $b['x']->shape[0];
        $patches = reshape(permute_dims(reshape($b['x'], [$n, 3, 2, 4, 2, 4]), [0, 2, 4, 1, 3, 5]), [$n, 4, 48]);   // 4 patches of 4x4
        $h = linear($patches, $p['embed.weight'], $p['embed.bias']);
        $h = concat([Skein\broadcast_to($p['cls'], [$n, 1, 16]), $h], 1) + $p['pos'];
        for ($i = 0; $i < 2; $i++) $h = transformer_block($h, block_params($p, "blocks.$i."), heads: 2, causal: false);
        $cls = reshape(slice($h, [[null, null], [0, 1]]), [$n, 16]);
        $scores = linear(layer_norm($cls, $p['ln.weight'], $p['ln.bias']), $p['head.weight'], $p['head.bias']);
        return ['scores' => $scores, 'loss' => cross_entropy($scores, $b['labels'])];
    };

    $m['bert'] = function (array $p, array $b, bool $training): array {
        [$n, $t] = $b['tokens']->shape->toArray();
        $masked = Skein\broadcast_to(reshape($b['padding'], [$n, 1, 1, $t]), [$n, 1, $t, $t]);   // PyTorch's key_padding_mask: no position looks at the padding
        $h = layer_norm(take($p['tok_emb'], $b['tokens'], 0) + $p['pos_emb'], $p['emb_ln.weight'], $p['emb_ln.bias']);
        for ($i = 0; $i < 2; $i++) $h = transformer_block($h, block_params($p, "blocks.$i."), heads: 2, causal: false, masked: $masked);
        $logits = linear(layer_norm($h, $p['ln.weight'], $p['ln.bias']), $p['head.weight'], $p['head.bias']);
        $nll = -reshape(take_along_axis(log_softmax($logits), reshape($b['targets'], [$n, $t, 1]), 2), [$n, $t]);
        return ['logits' => $logits, 'loss' => sum($nll * $b['predict']) / sum($b['predict'])];   // the masked positions only
    };

    $m['rnn'] = function (array $p, array $b, bool $training): array {
        [$ys] = lstm($b['x'], block_params($p, 'lstm.'));
        [, $h] = gru($ys, block_params($p, 'gru.'));
        $y = linear($h, $p['fc.weight'], $p['fc.bias']);
        return ['y' => $y, 'loss' => mse_loss($y, $b['y'])];
    };

    $m['unet'] = function (array $p, array $b, bool $training): array {
        $n = $b['t']->shape[0];
        $ab = take(Buffer::fromString(pack('g*', ...fam_ref()['alpha_bar']))->view(DType::Float32, [10]), $b['t'], 0);   // the noise level of each sample's step
        $ab = reshape($ab, [$n, 1, 1, 1]);
        $xt = sqrt($ab) * $b['x0'] + sqrt(1.0 - $ab) * $b['noise'];
        $freqs = Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(100.0) * $i / 4), range(0, 3))))->view(DType::Float32, [1, 4]);
        $ang = reshape(cast($b['t'], DType::Float32), [$n, 1]) * $freqs;
        $temb = silu(linear(concat([sin($ang), cos($ang)], 1), $p['time.weight'], $p['time.bias']));
        $h1 = silu(group_norm(conv2d($xt, $p['conv1.weight'], $p['conv1.bias'], padding: 1), 2, $p['gn1.weight'], $p['gn1.bias'])) + reshape($temb, [$n, 8, 1, 1]);
        $mid = silu(conv2d(avg_pool2d($h1, 2), $p['conv2.weight'], $p['conv2.bias'], padding: 1));
        $out = conv2d(concat([upsample_nearest2d($mid, 2), $h1], 1), $p['conv3.weight'], $p['conv3.bias'], padding: 1);
        return ['noise' => $out, 'loss' => mse_loss($out, $b['noise'])];
    };

    $m['vae'] = function (array $p, array $b, bool $training): array {
        $h = tanh(linear($b['x'], $p['enc.weight'], $p['enc.bias']));
        $mu = linear($h, $p['mu.weight'], $p['mu.bias']);
        $logvar = linear($h, $p['logvar.weight'], $p['logvar.bias']);
        $z = $training ? $mu + exp($logvar * 0.5) * $b['eps'] : $mu;   // the reparameterisation: the noise is an input
        $out = linear(tanh(linear($z, $p['dec.weight'], $p['dec.bias'])), $p['out.weight'], $p['out.bias']);
        $kl = mean(sum(1.0 + $logvar - $mu * $mu - exp($logvar), 1) * -0.5);
        return ['x' => $out, 'mu' => $mu, 'loss' => mse_loss($out, $b['x']) + $kl * 0.1];
    };
    return $m;
}

/*
 * The same families as layer objects (Skein\nn\Layer): the same functions in the same order, the weights named as above (the LSTM's and GRU's as
 * PyTorch names them: weight_ih_l0). Each is called with the batch and gives the outputs, the loss among them.
 */
final class FamMlp extends Layer
{
    public Linear $fc1, $fc2;
    public function __construct(Rng $r) { $this->fc1 = new Linear(8, 16, $r); $this->fc2 = new Linear(16, 4, $r); }
    public function __invoke(array $b): array
    {
        $y = $this->fc2(Skein\relu($this->fc1($b['x'])));
        return ['y' => $y, 'loss' => mse_loss($y, $b['y'])];
    }
}

final class FamCnn extends Layer
{
    public Conv2d $conv1, $conv2;
    public BatchNorm2d $bn1;
    public Linear $fc;
    public function __construct(Rng $r)
    {
        $this->conv1 = new Conv2d(3, 8, 3, $r, padding: 1);
        $this->bn1 = new BatchNorm2d(8);
        $this->conv2 = new Conv2d(8, 8, 3, $r, padding: 1);
        $this->fc = new Linear(8, 5, $r);
    }
    public function __invoke(array $b): array
    {
        $h = max_pool2d(Skein\relu($this->bn1($this->conv1($b['x']))), 2);
        $h = avg_pool2d(Skein\relu($this->conv2($h)), 4);
        $scores = $this->fc(reshape($h, [$h->shape[0], 8]));
        return ['scores' => $scores, 'loss' => cross_entropy($scores, $b['labels'])];
    }
}

final class FamVit extends Layer
{
    public Tensor|Expression $cls, $pos;
    public Linear $embed, $head;
    public LayerNorm $ln;
    /** @var list<TransformerBlock> */
    public array $blocks;
    public function __construct(Rng $r)
    {
        $this->embed = new Linear(48, 16, $r);
        $this->cls = Skein\nn\init\normal([1, 1, 16], $r);
        $this->pos = Skein\nn\init\normal([1, 5, 16], $r);
        $this->blocks = [new TransformerBlock(16, 2, $r, hidden: 32), new TransformerBlock(16, 2, $r, hidden: 32)];
        $this->ln = new LayerNorm(16);
        $this->head = new Linear(16, 3, $r);
    }
    public function __invoke(array $b): array
    {
        $n = $b['x']->shape[0];
        $patches = reshape(permute_dims(reshape($b['x'], [$n, 3, 2, 4, 2, 4]), [0, 2, 4, 1, 3, 5]), [$n, 4, 48]);
        $h = concat([Skein\broadcast_to($this->cls, [$n, 1, 16]), $this->embed($patches)], 1) + $this->pos;
        foreach ($this->blocks as $blk) $h = $blk($h);
        $scores = $this->head($this->ln(reshape(slice($h, [[null, null], [0, 1]]), [$n, 16])));
        return ['scores' => $scores, 'loss' => cross_entropy($scores, $b['labels'])];
    }
}

final class FamBert extends Layer
{
    public Tensor|Expression $tok_emb, $pos_emb;
    public LayerNorm $emb_ln, $ln;
    /** @var list<TransformerBlock> */
    public array $blocks;
    public Linear $head;
    public function __construct(Rng $r)
    {
        $this->tok_emb = Skein\nn\init\normal([12, 16], $r);
        $this->pos_emb = Skein\nn\init\normal([8, 16], $r);
        $this->emb_ln = new LayerNorm(16);
        $this->blocks = [new TransformerBlock(16, 2, $r, hidden: 32), new TransformerBlock(16, 2, $r, hidden: 32)];
        $this->ln = new LayerNorm(16);
        $this->head = new Linear(16, 12, $r);
    }
    public function __invoke(array $b): array
    {
        [$n, $t] = $b['tokens']->shape->toArray();
        $masked = Skein\broadcast_to(reshape($b['padding'], [$n, 1, 1, $t]), [$n, 1, $t, $t]);
        $h = $this->emb_ln(take($this->tok_emb, $b['tokens'], 0) + $this->pos_emb);
        foreach ($this->blocks as $blk) $h = $blk($h, $masked);
        $logits = $this->head($this->ln($h));
        $nll = -reshape(take_along_axis(log_softmax($logits), reshape($b['targets'], [$n, $t, 1]), 2), [$n, $t]);
        return ['logits' => $logits, 'loss' => sum($nll * $b['predict']) / sum($b['predict'])];
    }
}

final class FamRnn extends Layer
{
    public LSTM $lstm;
    public GRU $gru;
    public Linear $fc;
    public function __construct(Rng $r) { $this->lstm = new LSTM(4, 6, $r); $this->gru = new GRU(6, 6, $r); $this->fc = new Linear(6, 2, $r); }
    public function __invoke(array $b): array
    {
        [$ys] = $this->lstm($b['x']);
        [, $h] = $this->gru($ys);
        $y = $this->fc($h);
        return ['y' => $y, 'loss' => mse_loss($y, $b['y'])];
    }
}

final class FamUnet extends Layer
{
    public Linear $time;
    public Conv2d $conv1, $conv2, $conv3;
    public GroupNorm $gn1;
    public function __construct(Rng $r)
    {
        $this->time = new Linear(8, 8, $r);
        $this->conv1 = new Conv2d(1, 8, 3, $r, padding: 1);
        $this->gn1 = new GroupNorm(2, 8);
        $this->conv2 = new Conv2d(8, 8, 3, $r, padding: 1);
        $this->conv3 = new Conv2d(16, 1, 3, $r, padding: 1);
    }
    public function __invoke(array $b): array
    {
        $n = $b['t']->shape[0];
        $ab = reshape(take(Buffer::fromString(pack('g*', ...fam_ref()['alpha_bar']))->view(DType::Float32, [10]), $b['t'], 0), [$n, 1, 1, 1]);
        $xt = sqrt($ab) * $b['x0'] + sqrt(1.0 - $ab) * $b['noise'];
        $freqs = Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(100.0) * $i / 4), range(0, 3))))->view(DType::Float32, [1, 4]);
        $ang = reshape(cast($b['t'], DType::Float32), [$n, 1]) * $freqs;
        $temb = silu($this->time(concat([sin($ang), cos($ang)], 1)));
        $h1 = silu($this->gn1($this->conv1($xt))) + reshape($temb, [$n, 8, 1, 1]);
        $mid = silu($this->conv2(avg_pool2d($h1, 2)));
        $out = $this->conv3(concat([upsample_nearest2d($mid, 2), $h1], 1));
        return ['noise' => $out, 'loss' => mse_loss($out, $b['noise'])];
    }
}

final class FamVae extends Layer
{
    public Linear $enc, $mu, $logvar, $dec, $out;
    public function __construct(Rng $r)
    {
        $this->enc = new Linear(12, 16, $r); $this->mu = new Linear(16, 4, $r); $this->logvar = new Linear(16, 4, $r);
        $this->dec = new Linear(4, 16, $r); $this->out = new Linear(16, 12, $r);
    }
    public function __invoke(array $b): array
    {
        $h = tanh($this->enc($b['x']));
        $mu = $this->mu($h);
        $logvar = $this->logvar($h);
        $z = $this->training ? $mu + exp($logvar * 0.5) * $b['eps'] : $mu;
        $out = $this->out(tanh($this->dec($z)));
        $kl = mean(sum(1.0 + $logvar - $mu * $mu - exp($logvar), 1) * -0.5);
        return ['x' => $out, 'mu' => $mu, 'loss' => mse_loss($out, $b['x']) + $kl * 0.1];
    }
}

/** a family's layer-object model with the reference's values (the LSTM's and GRU's named as PyTorch names them) */
function fam_layer(string $fam): Layer
{
    $net = new (['mlp' => FamMlp::class, 'cnn' => FamCnn::class, 'vit' => FamVit::class, 'bert' => FamBert::class, 'rnn' => FamRnn::class, 'unet' => FamUnet::class, 'vae' => FamVae::class][$fam])(new Rng(seed: 4));
    $v = [];
    foreach (fam_ref()[$fam]['params'] + fam_ref()[$fam]['buffers'] as $k => $t) $v[preg_replace('/^(lstm|gru)\.(\w+)$/', '$1.$2_l0', $k)] = fam_tensor($t);
    return $net->load($v, strict: false);   /* (batch norm's step count is not in the reference) */
}

/** the entries of $p under $prefix, without it (a block's or a cell's parameters) */
function block_params(array $p, string $prefix): array
{
    $r = [];
    foreach ($p as $k => $v) if (str_starts_with($k, $prefix)) $r[substr($k, strlen($prefix))] = $v;
    return $r;
}

/** a tensor's values (from a device's memory too) */
function fam_host(Tensor $t): array
{
    return ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
}

/** an array's numbers in order, as a list */
function fam_flat(array $a): array
{
    $flat = [];
    array_walk_recursive($a, function ($v) use (&$flat) { $flat[] = $v; });
    return $flat;
}

/** the largest difference of $a from $want, relative to the largest magnitude of $want (at least 1) */
function fam_diff(array $a, array $want): float
{
    $a = fam_flat($a);
    $d = 0.0;
    $scale = max(1.0, ...array_map('abs', $want));
    foreach ($want as $i => $w) $d = max($d, abs($a[$i] - $w) / $scale);
    return $d;
}

foreach (array_keys(fam_models()) as $fam) {
    t("model family '$fam': three SGD steps and a run not training on every target (reference, each kind of ggml device, pjrt), against PyTorch: the losses, the outputs and the running statistics within 1e-3 (Float32); as layer objects the same losses and statistics exactly, the outputs within 1e-5", function () use ($fam) {
        $ref = fam_ref()[$fam];
        foreach (fam_targets() as $label => [$backend, $options]) {
            $values = array_map('fam_tensor', $ref['params']);
            $buffers = array_map('fam_tensor', $ref['buffers']);
            $batch = array_map('fam_tensor', $ref['batch']);
            $model = new Model($values, fam_models()[$fam], $buffers);
            $t = new Trainer($model, loss: fn($o) => $o['loss'], optimizer: new SGD(lr: fam_ref()['lr']), backend: $backend, options: $options);
            $losses = [];
            for ($s = 0; $s < fam_ref()['steps']; $s++) $losses[] = $t->step($batch);
            $d = fam_diff($losses, $ref['losses']);
            check($d < 1e-3, sprintf('%s on %s: losses %s, torch %s (%.2g)', $fam, $label, json_encode($losses), json_encode($ref['losses']), $d));
            $out = $model->run($batch, $backend, $options);
            foreach ($ref['outputs'] as $k => $want) {
                $d = fam_diff(fam_host($out[$k]), $want['data']);
                check($d < 1e-3, sprintf('%s on %s: output %s differs from torch by %.2g', $fam, $label, $k, $d));
            }
            foreach ($ref['final_buffers'] as $k => $want) {
                $d = fam_diff(fam_host($model->buffers[$k]), $want['data']);
                check($d < 1e-3, sprintf('%s on %s: buffer %s differs from torch by %.2g', $fam, $label, $k, $d));
            }
            /* the layer objects: the same graph, so the same numbers */
            $net = fam_layer($fam);
            $tl = new Trainer($net, loss: fn($b) => $net($b)['loss'], optimizer: new SGD(lr: fam_ref()['lr']), backend: $backend, options: $options);
            $ll = [];
            for ($s = 0; $s < fam_ref()['steps']; $s++) $ll[] = $tl->step($batch);
            check($ll === $losses, sprintf('%s on %s, layer objects: losses %s, the functions\' %s', $fam, $label, json_encode($ll), json_encode($losses)));
            $outs = $net->eval()($batch);
            foreach ($ref['outputs'] as $k => $want) {
                $d = fam_diff(fam_host((new Skein\Graph([$outs[$k]]))->withBackend($backend, $options)->compute([])[0]), fam_flat(fam_host($out[$k])));
                check($d < 1e-5, sprintf('%s on %s, layer objects: output %s differs from the functions\' by %.2g', $fam, $label, $k, $d));
            }
            foreach ($ref['final_buffers'] as $k => $want) check(fam_host($net->buffers()[$k]) === fam_host($model->buffers[$k]), "$fam on $label, layer objects: buffer $k");
        }
    });
}

t('random numbers: the same seed and offset give the same numbers on every target and a placement (uniform and dropout\'s mask equal, normal within 1e-6: Philox), and dropout keeps about 1 - p of the values, scaled; not training it is the identity', function () {
    $draw = function (Rng $rng) {
        $ones = Buffer::fromString(pack('g*', ...array_fill(0, 256, 1.0)))->view(DType::Float32, [256]);
        return new Skein\Graph(['uniform' => $rng->uniform([256]), 'normal' => $rng->normal([256]), 'dropped' => dropout($ones, 0.25, $rng), 'kept' => dropout($ones, 0.25, $rng, training: false) + 0.0]);
    };
    $want = null;
    $targets = fam_targets();
    $ggml = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
    if ($ggml) $targets['a placement over the ggml devices'] = ['auto', ['devices' => array_map(fn($d) => "ggml:$d", $ggml)]];   // (the numbers' steps stay together: units)
    foreach ($targets as $label => [$backend, $options]) {
        $rng = new Rng(seed: 7, offset: 3);
        $g = $draw($rng)->withBackend($backend, $options);
        $r = array_combine(array_keys($g->outputs), array_map('fam_host', $g->compute($rng->inputs())));
        if ($want === null) {
            $want = $r;
            $kept = count(array_filter($r['dropped'], fn($v) => $v > 0));
            check($kept > 256 * 0.6 && $kept < 256 * 0.9 && abs(max($r['dropped']) - 1 / 0.75) < 1e-6, "dropout kept $kept of 256");
            check($r['kept'] === array_fill(0, 256, 1.0), 'not training: the identity');
            continue;
        }
        check($r['uniform'] === $want['uniform'], "uniform on $label: not the reference's numbers");
        check($r['dropped'] === $want['dropped'], "dropout on $label: not the reference's mask");
        check(fam_diff($r['normal'], $want['normal']) < 1e-6, "normal on $label: not within 1e-6 of the reference's");
    }
});

t('a VAE drawing its noise in the graph (Model with an Rng): the same seed gives the same losses twice, and on every target the reference\'s within 1e-4 (the same numbers); each step draws new noise (the offset moves past the step\'s)', function () {
    $ref = fam_ref()['vae'];
    $vae = fam_models()['vae'];
    $want = null;
    foreach (fam_targets() as $label => [$backend, $options]) {
        $runs = [];
        for ($k = 0; $k < 2; $k++) {
            $rng = new Rng(seed: 11);
            $model = new Model(array_map('fam_tensor', $ref['params']), function (array $p, array $b, bool $training) use ($vae, $rng) {
                return $vae($p, ['eps' => $rng->normal([8, 4])] + $b, $training);
            }, rng: $rng);
            $t = new Trainer($model, loss: fn($o) => $o['loss'], optimizer: new SGD(lr: 0.0), backend: $backend, options: $options);   // (no update: the losses differ only by the noise)
            $l = [];
            for ($s = 0; $s < 3; $s++) $l[] = $t->step(['x' => fam_tensor($ref['batch']['x'])]);
            $runs[] = $l;
            check($rng->offset > 0, 'the offset moved');
        }
        check($runs[0] === $runs[1], "$label: the same seed, other losses: " . json_encode($runs));
        check(count(array_unique(array_map('strval', $runs[0]))) === 3, "$label: a step drew the noise of another: " . json_encode($runs[0]));
        if ($want === null) $want = $runs[0];
        else check(fam_diff($runs[0], $want) < 1e-4, "$label: losses " . json_encode($runs[0]) . ', the reference\'s ' . json_encode($want));
    }
});

t('a Model\'s buffers and Rng in a checkpoint: the CNN (batch norm\'s running statistics) and the VAE drawing its noise, 2 steps + save + resume + 2 steps == 4 steps (reference: the same losses and buffers)', function () {
    $dir = sys_get_temp_dir() . '/skein-families-' . getmypid();
    $vae = fam_models()['vae'];
    $make = [
        'cnn' => fn() => new Model(array_map('fam_tensor', fam_ref()['cnn']['params']), fam_models()['cnn'], array_map('fam_tensor', fam_ref()['cnn']['buffers'])),
        'vae' => function () use ($vae) {
            $rng = new Rng(seed: 5);
            return new Model(array_map('fam_tensor', fam_ref()['vae']['params']), fn($p, $b, $training) => $vae($p, ['eps' => $rng->normal([8, 4])] + $b, $training), rng: $rng);
        },
    ];
    try {
        foreach ($make as $fam => $model) {
            $batch = array_map('fam_tensor', fam_ref()[$fam]['batch']);
            unset($batch['eps']);
            $opts = [fn($o) => $o['loss'], new SGD(lr: 0.05)];
            $whole = new Trainer($model(), loss: $opts[0], optimizer: $opts[1], backend: 'reference');
            $want = [];
            for ($s = 0; $s < 4; $s++) $want[] = $whole->step($batch);
            $a = new Trainer($model(), loss: $opts[0], optimizer: new SGD(lr: 0.05), backend: 'reference');
            $got = [$a->step($batch), $a->step($batch)];
            $a->save($dir);
            $b = Trainer::resume($dir, $opts[0], $model(), backend: 'reference');
            $got[] = $b->step($batch);
            $got[] = $b->step($batch);
            check($got === $want, "$fam: losses " . json_encode($got) . ', without the checkpoint ' . json_encode($want));
            foreach ($whole->model->buffers as $k => $v) check($b->model->buffers[$k]->toArray() === $v->toArray(), "$fam: buffer $k");
            array_map('unlink', glob("$dir/*"));
        }
    } finally {
        array_map('unlink', glob("$dir/*"));
        @rmdir($dir);
    }
});

t('a placed graph whose Bool mask only a named operation reads (the BERT family\'s padding mask, read by attention): placed over the ggml devices (withBackend auto), it computes what it computes on each device (round 53: the mask was asked of the backend together with the attention, which ggml\'s fused kernels did not claim under the priority \'accurate\', so no target could run the reshape of the mask)', function () {
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    $ref = fam_ref()['bert'];
    $outs = (fam_models()['bert'])(array_map('fam_tensor', $ref['params']), array_map('fam_tensor', $ref['batch']), false);
    $g = new Skein\Graph(['logits' => $outs['logits']]);
    foreach ($devs as $d) {
        $want = fam_flat(fam_host($g->withBackend('ggml', ['device' => $d])->compute([])[0]));
        $got = fam_flat(fam_host($g->withBackend('auto', ['devices' => ["ggml:$d"]])->compute([])[0]));
        check(fam_diff($got, $want) < 1e-5, "$d: placed and not placed differ by " . fam_diff($got, $want));
    }
});
