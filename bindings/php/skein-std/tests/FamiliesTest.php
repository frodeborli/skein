<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input, Parameter};
use Skein\nn\{Linear, Conv2d, BatchNorm2d, LayerNorm, GroupNorm, LSTM, GRU, TransformerBlock};
use Skein\train\{AdamW, Rng, SGD, Trainer};
use function Skein\nn\internal\training;
use Skein\{BroadcastTo, Cast, Concat, Cos, CrossEntropy, Exp, LogSoftmax, Mean, Permute, Relu, Reshape, Silu, Sin, Slice, Sqrt, Sum, Take, TakeAlongAxis, Tanh, Where};
use Skein\nn\functional\{AvgPool2d, Dropout, MaxPool2d, MseLoss, UpsampleNearest2d};

/*
 * Model families end to end: each trains three SGD steps and runs not training after them, on every target (the reference backend, each kind of
 * ggml device, pjrt), against PyTorch (tests/tools/families_torch.py: the same initial values, batches, losses and outputs). Each family is a class
 * extending Expression built of layers (docs/glossary.md) on Inputs shaped as its batch; its layers are named (name:) as PyTorch names their
 * Parameters, which get the reference's values (load_state_dict()).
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

/** a Parameter of the reference's starting value (the families' own, not a layer's) */
function fam_param(string $name, Rng $r, array $shape): Parameter
{
    return new Parameter(Skein\nn\init\normal($shape, $r), $name);
}

final class FamMlp extends Expression
{
    public Linear $fc1, $fc2;
    public function __construct(array $b, Rng $r) { $this->fc1 = new Linear(8, 16, $b['x'], rng: $r, name: 'fc1'); $this->fc2 = new Linear(16, 4, new Relu($this->fc1), rng: $r, name: 'fc2'); parent::__construct($this->fc2); }
}

final class FamCnn extends Expression
{
    public Conv2d $conv1, $conv2;
    public BatchNorm2d $bn1;
    public Linear $fc;
    public function __construct(array $b, Rng $r)
    {
        $this->conv1 = new Conv2d(3, 8, 3, $b['x'], padding: 1, rng: $r, name: 'conv1');
        $this->bn1 = new BatchNorm2d(8, $this->conv1, name: 'bn1');
        $h = new MaxPool2d(new Relu($this->bn1), 2);
        $this->conv2 = new Conv2d(8, 8, 3, $h, padding: 1, rng: $r, name: 'conv2');
        $h = new AvgPool2d(new Relu($this->conv2), 4);                       // [N, 8, 1, 1]
        $this->fc = new Linear(8, 5, new Reshape($h, [$h->shape[0], 8]), rng: $r, name: 'fc');
        parent::__construct($this->fc);
    }
}

final class FamVit extends Expression
{
    public Parameter $cls, $pos;
    public Linear $embed, $head;
    public LayerNorm $ln;
    /** @var list<TransformerBlock> */
    public array $blocks = [];
    public function __construct(array $b, Rng $r)
    {
        $n = $b['x']->shape[0];
        $patches = new Reshape(new Permute(new Reshape($b['x'], [$n, 3, 2, 4, 2, 4]), [0, 2, 4, 1, 3, 5]), [$n, 4, 48]);   // 4 patches of 4x4
        $this->embed = new Linear(48, 16, $patches, rng: $r, name: 'embed');
        $this->cls = fam_param('cls', $r, [1, 1, 16]);
        $this->pos = fam_param('pos', $r, [1, 5, 16]);
        $h = new Concat([new BroadcastTo($this->cls, [$n, 1, 16]), $this->embed], 1) + $this->pos;
        for ($i = 0; $i < 2; $i++) $h = $this->blocks[] = new TransformerBlock(16, 2, $h, hidden: 32, rng: $r, name: "blocks.$i");
        $this->ln = new LayerNorm(16, new Reshape(new Slice($h, [[null, null], [0, 1]]), [$n, 16]), name: 'ln');
        $this->head = new Linear(16, 3, $this->ln, rng: $r, name: 'head');
        parent::__construct($this->head);
    }
}

final class FamBert extends Expression
{
    public Parameter $tok_emb, $pos_emb;
    public LayerNorm $emb_ln, $ln;
    /** @var list<TransformerBlock> */
    public array $blocks = [];
    public Linear $head;
    public function __construct(array $b, Rng $r)
    {
        [$n, $t] = $b['tokens']->shape->toArray();
        $masked = new BroadcastTo(new Reshape($b['padding'], [$n, 1, 1, $t]), [$n, 1, $t, $t]);   // PyTorch's key_padding_mask: no position looks at the padding
        $this->tok_emb = fam_param('tok_emb', $r, [12, 16]);
        $this->pos_emb = fam_param('pos_emb', $r, [8, 16]);
        $h = $this->emb_ln = new LayerNorm(16, new Take($this->tok_emb, $b['tokens'], 0) + $this->pos_emb, name: 'emb_ln');
        for ($i = 0; $i < 2; $i++) $h = $this->blocks[] = new TransformerBlock(16, 2, $h, hidden: 32, masked: $masked, rng: $r, name: "blocks.$i");
        $this->ln = new LayerNorm(16, $h, name: 'ln');
        $this->head = new Linear(16, 12, $this->ln, rng: $r, name: 'head');
        parent::__construct($this->head);
    }
}

final class FamRnn extends Expression
{
    public LSTM $lstm;
    public GRU $gru;
    public Linear $fc;
    public function __construct(array $b, Rng $r)
    {
        $this->lstm = new LSTM(4, 6, $b['x'], rng: $r, name: 'lstm');
        $this->gru = new GRU(6, 6, $this->lstm, rng: $r, name: 'gru');
        $this->fc = new Linear(6, 2, $this->gru->hidden, rng: $r, name: 'fc');   // the last state
        parent::__construct($this->fc);
    }
}

final class FamUnet extends Expression
{
    public Linear $time;
    public Conv2d $conv1, $conv2, $conv3;
    public GroupNorm $gn1;
    public function __construct(array $b, Rng $r)
    {
        $n = $b['t']->shape[0];
        $ab = new Reshape(new Take(Buffer::fromString(pack('g*', ...fam_ref()['alpha_bar']))->view(DType::Float32, [10]), $b['t'], 0), [$n, 1, 1, 1]);   // each sample's noise level
        $xt = new Sqrt($ab) * $b['x0'] + new Sqrt(1.0 - $ab) * $b['noise'];
        $freqs = Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(100.0) * $i / 4), range(0, 3))))->view(DType::Float32, [1, 4]);
        $ang = new Reshape(new Cast($b['t'], DType::Float32), [$n, 1]) * $freqs;
        $this->time = new Linear(8, 8, new Concat([new Sin($ang), new Cos($ang)], 1), rng: $r, name: 'time');
        $temb = new Silu($this->time);
        $this->conv1 = new Conv2d(1, 8, 3, $xt, padding: 1, rng: $r, name: 'conv1');
        $this->gn1 = new GroupNorm(2, 8, $this->conv1, name: 'gn1');
        $h1 = new Silu($this->gn1) + new Reshape($temb, [$n, 8, 1, 1]);
        $this->conv2 = new Conv2d(8, 8, 3, new AvgPool2d($h1, 2), padding: 1, rng: $r, name: 'conv2');
        $this->conv3 = new Conv2d(16, 1, 3, new Concat([new UpsampleNearest2d(new Silu($this->conv2), 2), $h1], 1), padding: 1, rng: $r, name: 'conv3');
        parent::__construct($this->conv3);
    }
}

/** the VAE: its reconstruction, and its mean and KL term (->mu, ->kl); the noise of the reparameterisation $b['eps'] (an Input, or drawn: Rng::normal()) */
final class FamVae extends Expression
{
    public Linear $enc, $mu, $logvar, $dec, $out;
    public readonly Expression $kl;
    public function __construct(array $b, Rng $r)
    {
        $this->enc = new Linear(12, 16, $b['x'], rng: $r, name: 'enc');
        $h = new Tanh($this->enc);
        $this->mu = new Linear(16, 4, $h, rng: $r, name: 'mu');
        $this->logvar = new Linear(16, 4, $h, rng: $r, name: 'logvar');
        $z = new Where(training(), $this->mu + new Exp($this->logvar * 0.5) * $b['eps'], $this->mu);   // the reparameterisation in training
        $this->dec = new Linear(4, 16, $z, rng: $r, name: 'dec');
        $this->out = new Linear(16, 12, new Tanh($this->dec), rng: $r, name: 'out');
        $this->kl = new Mean(new Sum(1.0 + $this->logvar - $this->mu * $this->mu - new Exp($this->logvar), 1) * -0.5);
        parent::__construct($this->out);
    }
}

/**
 * a family: [its model (a Graph: the outputs the reference compares, and what the loss reads), the loss (fn($out, $batch)), the block]. $eps:
 * the VAE's noise in the graph (else the batch's)
 */
function fam_model(string $fam, ?Expression $eps = null): array
{
    $ref = fam_ref()[$fam];
    $b = [];
    foreach ($ref['batch'] as $k => $t) $b[$k] = new Input($k, fam_tensor($t)->dtype, $t['shape']);
    if ($eps !== null) $b['eps'] = $eps;
    $r = new Rng(seed: 4);
    $net = match ($fam) { 'mlp' => new FamMlp($b, $r), 'cnn' => new FamCnn($b, $r), 'vit' => new FamVit($b, $r), 'bert' => new FamBert($b, $r), 'rnn' => new FamRnn($b, $r),
        'unet' => new FamUnet($b, $r), 'vae' => new FamVae($b, $r) };
    $v = [];
    foreach ($ref['params'] + $ref['buffers'] as $k => $t) $v[preg_replace('/^(lstm|gru)\.(\w+)$/', '$1.$2_l0', $k)] = fam_tensor($t);
    Skein\nn\load_state_dict($net, $v, strict: false);   /* (batch norm's step count is not in the reference) */
    [$model, $loss] = match ($fam) {
        'mlp' => [new Graph(['y' => $net]), fn($o, $b) => new MseLoss($o['y'], $b['y'])],
        'cnn', 'vit' => [new Graph(['scores' => $net]), fn($o, $b) => new CrossEntropy($o['scores'], $b['labels'])],
        'bert' => [new Graph(['logits' => $net]), function ($o, $b) {
            [$n, $t] = $b['tokens']->shape->toArray();
            $nll = -new Reshape(new TakeAlongAxis(new LogSoftmax($o['logits']), new Reshape($b['targets'], [$n, $t, 1]), 2), [$n, $t]);
            return new Sum($nll * $b['predict']) / new Sum($b['predict']);   // the masked positions only
        }],
        'rnn' => [new Graph(['y' => $net]), fn($o, $b) => new MseLoss($o['y'], $b['y'])],
        'unet' => [new Graph(['noise' => $net]), fn($o, $b) => new MseLoss($o['noise'], $b['noise'])],
        'vae' => [new Graph(['x' => $net, 'mu' => $net->mu, 'kl' => $net->kl]), fn($o, $b) => new MseLoss($o['x'], $b['x']) + $o['kl'] * 0.1],
    };
    return [$model, $loss, $net];
}

/** the entries of $p under $prefix, without it (a block's or a cell's parameters: ProjectTest's pipeline) */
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

foreach (array_keys(fam_ref()) as $fam) {
    if (!is_array(fam_ref()[$fam]) || !isset(fam_ref()[$fam]['params'])) continue;
    t("model family '$fam': three SGD steps and a run not training on every target (reference, each kind of ggml device, pjrt), against PyTorch: the losses, the outputs and the running statistics within 1e-3 (Float32)", function () use ($fam) {
        $ref = fam_ref()[$fam];
        foreach (fam_targets() as $label => [$backend, $options]) {
            [$model, $loss, $net] = fam_model($fam);
            $batch = array_map('fam_tensor', $ref['batch']);
            $t = new Trainer($model, loss: $loss, optimizer: new SGD(lr: fam_ref()['lr']), backend: $backend, options: $options, project: P());
            $losses = [];
            for ($s = 0; $s < fam_ref()['steps']; $s++) $losses[] = $t->step($batch)->value;
            if ($dump = getenv('FAM_LOSSES')) file_put_contents($dump, json_encode([$fam, $label, $losses]) . "\n", FILE_APPEND);   /* (to compare with another build) */
            $d = fam_diff($losses, $ref['losses']);
            check($d < 1e-3, sprintf('%s on %s: losses %s, torch %s (%.2g)', $fam, $label, json_encode($losses), json_encode($ref['losses']), $d));
            $out = array_combine(array_keys($model->outputs), (new Skein\Project(prefer: 'accuracy', backend: $backend, options: $options))->compute($model, array_intersect_key($batch, $model->inputs)));   // not training (the default)
            foreach ($ref['outputs'] as $k => $want) {
                $d = fam_diff(fam_host($out[$k]), $want['data']);
                check($d < 1e-3, sprintf('%s on %s: output %s differs from torch by %.2g', $fam, $label, $k, $d));
            }
            foreach ($ref['final_buffers'] as $k => $want) {
                $d = fam_diff(fam_host(Skein\nn\state_dict($net)[$k]), $want['data']);
                check($d < 1e-3, sprintf('%s on %s: buffer %s differs from torch by %.2g', $fam, $label, $k, $d));
            }
            if ($fam === 'cnn') check($net->bn1->num_batches_tracked->value->value === fam_ref()['steps'], "$fam on $label: num_batches_tracked " . $net->bn1->num_batches_tracked->value->value);
        }
    });
}

t('BF16 autocast, the default (widen round 14, Frode\'s decision; an opt-in in round 13): a Trainer of an Expression computes at matmul precision \'medium\' by default (its convolutions and their gradients with BFloat16 operands and Float32 sums: the plan\'s conv_bf16 counter above 0; the weights and the optimizer in Float32); settings matmulPrecision \'high\' opts out (counter 0). The families\' CNN trained 30 AdamW steps on ggml-cuda converges as the Float32 opt-out does: the loss falls to under a third, every step within 2e-2 of the opt-out\'s, relative to the first loss', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cuda:0)\n"; return; }
    $bf16 = function (Trainer $t) {   /* the plan's count of convolutions computed with BFloat16 operands */
        $g = (fn() => end($this->graphs))->call($t);
        $n = 0;
        $p = $t->project->plan($g);
        array_walk_recursive($p, function ($v, $k) use (&$n) { if ($k === 'conv_bf16') $n += $v; });
        return $n;
    };
    $runs = $conv = [];
    foreach (['default' => [], 'high' => ['matmulPrecision' => 'high']] as $label => $settings) {
        [$model, $loss] = fam_model('cnn');
        $batch = array_map('fam_tensor', fam_ref()['cnn']['batch']);
        $t = new Trainer($model, loss: $loss, optimizer: new AdamW(lr: 1e-2), backend: 'ggml', options: ['device' => 'ggml-cuda:0'], project: new Skein\Project(), settings: $settings);
        for ($s = 0; $s < 30; $s++) $runs[$label][] = $t->step($batch)->value;
        $conv[$label] = $bf16($t);
    }
    check($conv['default'] > 0 && $conv['high'] === 0, 'convolutions with BFloat16 operands: ' . json_encode($conv));
    [$a, $f] = [$runs['default'], $runs['high']];
    $d = 0.0;
    foreach ($f as $i => $v) $d = max($d, abs($a[$i] - $v) / $f[0]);
    if (getenv('SHOW')) printf("     autocast %.5f .. %.5f, high %.5f .. %.5f, at most %.3g apart (of the first loss)\n", $a[0], end($a), $f[0], end($f), $d);
    check(end($f) < $f[0] / 3 && end($a) < $a[0] / 3, 'the losses do not fall to a third: ' . json_encode([$a[0], end($a), $f[0], end($f)]));
    check($d < 2e-2, sprintf('autocast off the Float32 opt-out by %.3g of the first loss', $d));
});

/** (compiler 4, autocast) the training step's stored dtypes summed over its plans' stats: [every value's, the products'] by dtype name, lower case */
function fam_stored(Trainer $t): array
{
    $g = (fn() => end($this->graphs))->call($t);
    $all = $mm = [];
    foreach ($t->project->stats($g)['plans'] ?? [] as $pl) {
        foreach ($pl['value_dtypes'] ?? [] as $k => $n) $all[strtolower($k)] = ($all[strtolower($k)] ?? 0) + $n;
        foreach ($pl['product_dtypes'] ?? [] as $k => $n) $mm[strtolower($k)] = ($mm[strtolower($k)] ?? 0) + $n;
    }
    return [$all, $mm];
}

t('autocast (compiler 4): a training step on ggml-cuda at the default precision (\'medium\') stores the values between its operations as torch.autocast does: the products\' results (and the values computed from them element-wise) in BFloat16, the sensitive set (norms, softmax, the loss, the optimizer\'s weights and moments) in Float32; at \'high\' every value as written (Float32). An MLP and a small ViT (attention, layer norms, GELU), AdamW', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cuda:0)\n"; return; }
    foreach (['mlp', 'vit'] as $fam) {
        foreach (['default' => [], 'high' => ['matmulPrecision' => 'high']] as $label => $settings) {
            [$model, $loss] = fam_model($fam);
            $batch = array_map('fam_tensor', fam_ref()[$fam]['batch']);
            $t = new Trainer($model, loss: $loss, optimizer: new AdamW(lr: 1e-2), backend: 'ggml', options: ['device' => 'ggml-cuda:0'], project: new Skein\Project(), settings: $settings);
            for ($s = 0; $s < 2; $s++) $t->step($batch);
            [$all, $mm] = fam_stored($t);
            if (getenv('SHOW')) printf("     %s %s: values %s, products %s\n", $fam, $label, json_encode($all), json_encode($mm));
            if ($label === 'default') {
                check(($mm['bfloat16'] ?? 0) > 0 && ($all['bfloat16'] ?? 0) > ($mm['bfloat16'] ?? 0), "$fam: no BFloat16 products' or other values at the default: " . json_encode([$all, $mm]));
                check(($all['float32'] ?? 0) > 0, "$fam: no Float32 values (the sensitive set) at the default: " . json_encode($all));
            } else check(!isset($all['bfloat16']) && !isset($mm['bfloat16']), "$fam: BFloat16 values at 'high': " . json_encode([$all, $mm]));
        }
    }
});

t('autocast (compiler 4): the loss curve of a training step at the default precision is as far from torch\'s Float32 curve as torch.autocast(BFloat16)\'s is, within 1.5 times: an MLP, a small ViT and a BERT-style encoder, 20 AdamW steps (lr 1e-2) on ggml-cuda from the same initial values and batch as torch (tests/tools/autocast_torch.py: torch\'s BFloat16 and Float32 curves on CUDA, data/families-autocast-torch.json). The bound: 1.5 times the largest distance of torch\'s BFloat16 curve from its Float32 one (relative to the first loss), measured on black (RTX PRO 6000): MLP 2.2e-3, ViT 0.104, BERT 3.3e-3. (Not the distance to torch\'s BFloat16 curve: two BFloat16 computations each within the noise of Float32 can be twice it apart, the MLP\'s first losses 10.063 and 10.021 around Float32\'s 10.044)', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cuda:0)\n"; return; }
    $ref = json_decode(file_get_contents(__DIR__ . '/data/families-autocast-torch.json'), true);
    foreach (['mlp', 'vit', 'bert'] as $fam) {
        [$model, $loss] = fam_model($fam);
        $batch = array_map('fam_tensor', fam_ref()[$fam]['batch']);
        $t = new Trainer($model, loss: $loss, optimizer: new AdamW(lr: $ref['lr']), backend: 'ggml', options: ['device' => 'ggml-cuda:0'], project: new Skein\Project());
        $got = [];
        for ($s = 0; $s < $ref['steps']; $s++) $got[] = $t->step($batch)->value;
        [$f32, $b16] = [$ref[$fam]['float32'], $ref[$fam]['bfloat16']];
        $noise = 0.0; $d = 0.0;
        foreach ($f32 as $i => $v) { $noise = max($noise, abs($b16[$i] - $v) / $f32[0]); $d = max($d, abs($got[$i] - $v) / $f32[0]); }
        if (getenv('SHOW')) printf("     %s: %.5f .. %.5f (torch Float32 %.5f .. %.5f, BFloat16 %.5f .. %.5f), at most %.3g from Float32, torch's BFloat16 %.3g\n", $fam, $got[0], end($got), $f32[0], end($f32), $b16[0], end($b16), $d, $noise);
        check($d <= 1.5 * $noise, sprintf('%s: %.3g from torch\'s Float32 curve (of the first loss), beyond 1.5 times torch\'s BFloat16 %.3g: %s', $fam, $d, $noise, json_encode($got)));
    }
});

t('BF16 autocast, the default, on a small LLM (widen round 14): SmolLM2-135M (SMOL_DIR, a safetensors directory) fine-tuned 12 AdamW steps on ggml-cuda by the Trainer\'s default and with matmulPrecision \'high\': the default\'s losses are not the opt-out\'s bits (BFloat16 products ran), its products with the weights the optimizer updates read their BFloat16 copy (the plan\'s matmul_bf16_weights counter; 0 at \'high\'), the loss falls in both, and the largest step gap to the opt-out (relative to the first loss) within 1.5 times torch\'s bf16-autocast gap in the same setup (data/autocast-gap-smollm2.json)', function () {
    $dir = getenv('SMOL_DIR') ?: getenv('HOME') . '/models/smollm2-135m';
    if (!is_file("$dir/config.json")) { echo "     (skipped: set SMOL_DIR)\n"; return; }
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cuda:0)\n"; return; }
    $vocab = json_decode(file_get_contents("$dir/config.json"), true)['vocab_size'];
    $rows = [];
    for ($b = 0; $b < 2; $b++) { $r = []; for ($i = 0; $i <= 256; $i++) $r[] = ($b * 7919 + $i * 31 + 3) % $vocab; $rows[] = $r; }
    $batch = Skein\text\next_token_batch($rows);
    $runs = [];
    foreach (['default' => [], 'high' => ['matmulPrecision' => 'high']] as $label => $settings) {
        $t = new Trainer(Skein\models\load($dir), loss: fn($o, $b) => new Skein\CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-4),
            precision: DType::Float32, devices: ['ggml:ggml-cuda:0'], settings: $settings);
        for ($s = 0; $s < 12; $s++) $runs[$label][] = $t->step($batch)->value;
        $n = 0;   /* (widen round 14) the plan's products of a weight the optimizer updates, read as its BFloat16 copy */
        $pl = $t->project->stats((fn() => end($this->graphs))->call($t));
        array_walk_recursive($pl, function ($v, $k) use (&$n) { if ($k === 'matmul_bf16_weights') $n += $v; });
        $wprod[$label] = $n;
        unset($t);
        gc_collect_cycles();
    }
    [$a, $f] = [$runs['default'], $runs['high']];
    $d = 0.0;
    foreach ($f as $i => $v) $d = max($d, abs($a[$i] - $v) / $f[0]);
    if (getenv('SHOW')) printf("     autocast %.5f .. %.5f, high %.5f .. %.5f, at most %.3g apart (of the first loss)\n", $a[0], end($a), $f[0], end($f), $d);
    check($a !== $f, 'the default computed the opt-out\'s bits: no BFloat16 products');
    check($wprod['default'] > 0 && $wprod['high'] === 0, 'products of the trained weights in BFloat16: ' . json_encode($wprod));
    check(end($a) < 0.9 * $a[0] && end($f) < 0.9 * $f[0], 'the losses do not fall: ' . json_encode([$a[0], end($a), $f[0], end($f)]));
    /* (relative to what autocast itself does: torch's bf16-autocast gap against fp32 in this exact setup, data/autocast-gap-smollm2.json, made by
     * tools/benchmarks/training/autocast_gap.py; Skein's gap within 1.5 times it) */
    $fx = json_decode(file_get_contents(__DIR__ . '/data/autocast-gap-smollm2.json'), true);
    if (getenv('SHOW')) printf("     torch's gap %.3g, Skein's %.3g (%.2f times)\n", $fx['gap'], $d, $d / $fx['gap']);
    check($d <= 1.5 * $fx['gap'], sprintf('autocast off the Float32 opt-out by %.3g of the first loss, torch\'s own gap %.3g (bound 1.5 times)', $d, $fx['gap']));
});

t('random numbers: the same seed and offset give the same numbers on every target and a placement (uniform and dropout\'s mask equal, normal within 1e-6: Philox), and dropout keeps about 1 - p of the values, scaled; not training it is the identity', function () {
    $draw = function (Rng $rng) {
        $ones = Buffer::fromString(pack('g*', ...array_fill(0, 256, 1.0)))->view(DType::Float32, [256]);
        return new Skein\Graph(['uniform' => $rng->uniform([256]), 'normal' => $rng->normal([256]), 'dropped' => new Dropout($ones, 0.25, $rng), 'kept' => new Dropout($ones, 0.25, $rng, training: false) + 0.0]);
    };
    $want = null;
    $targets = fam_targets();
    $ggml = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
    if ($ggml) $targets['a placement over the ggml devices'] = ['auto', ['devices' => array_map(fn($d) => "ggml:$d", $ggml)]];   // (the numbers' steps stay together: units)
    foreach ($targets as $label => [$backend, $options]) {
        $rng = new Rng(seed: 7, offset: 3);
        $g = $draw($rng);
        $r = array_combine(array_keys($g->outputs), array_map('fam_host', (new Skein\Project(prefer: 'accuracy', backend: $backend, options: $options))->compute($g, [])));   // (the Rng's seed and offset: Parameters)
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

t('a VAE drawing its noise in the graph (an Rng): the same seed gives the same losses twice, and on every target the reference\'s within 1e-4 (the same numbers); each step draws new noise (the offset moves past the step\'s: the update of the Rng\'s offset)', function () {
    $ref = fam_ref()['vae'];
    $want = null;
    foreach (fam_targets() as $label => [$backend, $options]) {
        $runs = [];
        for ($k = 0; $k < 2; $k++) {
            $rng = new Rng(seed: 11);
            [$model, $loss] = fam_model('vae', $rng->normal([8, 4]));
            $t = new Trainer($model, loss: $loss, optimizer: new SGD(lr: 0.0), backend: $backend, options: $options, project: P());   // (no update: the losses differ only by the noise)
            $l = [];
            for ($s = 0; $s < 3; $s++) $l[] = $t->step(['x' => fam_tensor($ref['batch']['x'])])->value;
            $runs[] = $l;
            check($rng->offset > 0, 'the offset moved');
        }
        check($runs[0] === $runs[1], "$label: the same seed, other losses: " . json_encode($runs));
        check(count(array_unique(array_map('strval', $runs[0]))) === 3, "$label: a step drew the noise of another: " . json_encode($runs[0]));
        if ($want === null) $want = $runs[0];
        else check(fam_diff($runs[0], $want) < 1e-4, "$label: losses " . json_encode($runs[0]) . ', the reference\'s ' . json_encode($want));
    }
});

t('a model\'s Parameters that are not trained in a checkpoint: the CNN (batch norm\'s running statistics) and the VAE drawing its noise (its Rng\'s offset), 2 steps + save + resume + 2 steps == 4 steps (reference: the same losses and buffers)', function () {
    $dir = sys_get_temp_dir() . '/skein-families-' . getmypid();
    $make = ['cnn' => fn() => fam_model('cnn'), 'vae' => fn() => fam_model('vae', (new Rng(seed: 5))->normal([8, 4]))];
    try {
        foreach ($make as $fam => $model) {
            $batch = array_map('fam_tensor', fam_ref()[$fam]['batch']);
            unset($batch['eps']);
            [$m, $loss] = $model();
            $whole = new Trainer($m, loss: $loss, optimizer: new SGD(lr: 0.05), backend: 'reference', project: P());
            $want = [];
            for ($s = 0; $s < 4; $s++) $want[] = $whole->step($batch)->value;
            [$m, $loss] = $model();
            $a = new Trainer($m, loss: $loss, optimizer: new SGD(lr: 0.05), backend: 'reference', project: P());
            $got = [$a->step($batch)->value, $a->step($batch)->value];
            $a->save($dir);
            [$m, $loss] = $model();
            $b = Trainer::resume($dir, $loss, $m, backend: 'reference', project: P());
            $got[] = $b->step($batch)->value;
            $got[] = $b->step($batch)->value;
            check($got === $want, "$fam: losses " . json_encode($got) . ', without the checkpoint ' . json_encode($want));
            foreach ($whole->buffers as $k => $p) check($b->buffers[$k]->value->toArray() === $p->value->toArray(), "$fam: buffer $k");
            array_map('unlink', glob("$dir/*"));
        }
    } finally {
        array_map('unlink', glob("$dir/*"));
        @rmdir($dir);
    }
});

t('a placed graph whose Bool mask only a named operation reads (the BERT family\'s padding mask, read by attention): placed over the ggml devices (backend auto), it computes what it computes on each device (round 53: the mask was asked of the backend together with the attention, which ggml\'s fused kernels did not claim under prefer \'accuracy\', so no target could run the reshape of the mask)', function () {
    $devs = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    $ref = fam_ref()['bert'];
    [$model] = fam_model('bert');
    $g = $model->withInputs(array_intersect_key(array_map('fam_tensor', $ref['batch']), $model->inputs));
    foreach ($devs as $d) {
        $want = fam_flat(fam_host((new Skein\Project(prefer: 'accuracy', backend: 'ggml', options: ['device' => $d]))->compute($g, [])[0]));
        $got = fam_flat(fam_host((new Skein\Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => ["ggml:$d"]]))->compute($g, [])[0]));
        check(fam_diff($got, $want) < 1e-5, "$d: placed and not placed differ by " . fam_diff($got, $want));
    }
});
