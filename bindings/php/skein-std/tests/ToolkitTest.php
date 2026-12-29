<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\train\{AdamW, Adam, SGD, Lion, Adafactor, RMSprop, Adagrad, Schedule};
use Skein\{Mean, Slice, Sum, Tanh};
use Skein\nn\functional\{Affine, Conv1d, Conv2d, Dropout, TransformerBlock};

function toolkit_ref(): array
{
    static $r = null;
    return $r ??= json_decode(file_get_contents(__DIR__ . '/data/toolkit-torch.json'), true);
}

function f64(array $flat, array $shape): Buffers\Tensor
{
    return Buffer::fromString(pack('e*', ...$flat))->view(DType::Float64, $shape);
}

/** the toy problem of toolkit_torch.py: its loss over Inputs, the initial values, the data */
function toolkit_problem(int $rows = 16): array
{
    $r = toolkit_ref();
    $p = [];
    foreach ($r['shapes'] as $k => $sh) $p[$k] = new Input($k, DType::Float64, $sh);
    $x = new Input('x', DType::Float64, [$rows, 6]); $y = new Input('y', DType::Float64, [$rows, 3]);
    $h = new Tanh(new Affine($x, $p['w1'], $p['b1']));
    $d = new Affine($h, $p['w2'], $p['b2']) - $y;
    $loss = new Mean($d * $d);
    $vals = [];
    foreach ($r['shapes'] as $k => $sh) $vals[$k] = f64($r['init'][$k], $sh);
    return [$loss, $p, $vals, ['x' => f64($r['x'], [16, 6]), 'y' => f64($r['y'], [16, 3])]];
}

function toolkit_run(string $name, $opt, ?Schedule $s = null, int $accumulate = 0): array
{
    [$loss, $p, $vals, $data] = toolkit_problem();
    $opt->project = Skein\internal\reference();
    $st = $opt->state($vals);
    $l = [];
    if ($accumulate) {   /* the same batch in $accumulate micro-batches: the mean of their gradients is the batch's */
        [$micro, $pm] = toolkit_problem(16 / $accumulate);   /* (its mean over the micro-batch's rows) */
        [$gG, $aG] = [$opt->gradients($micro, $pm), $opt->apply($p)];
        $rows = fn($t, $i, $n) => P()->compute(new Slice($t, [[$i * $n, ($i + 1) * $n]]));
        for ($k = 0; $k < 15; $k++) {
            $mb = [];
            for ($i = 0; $i < $accumulate; $i++) $mb[] = ['x' => $rows($data['x'], $i, 16 / $accumulate), 'y' => $rows($data['y'], $i, 16 / $accumulate)];
            $l[] = $opt->stepAccumulated($gG, $aG, $vals, $st, $k + 1, $mb);
        }
    } else {
        $g = $opt->graph($loss, $p);
        for ($k = 0; $k < 15; $k++) {
            if ($s) $opt->lr = $s->lr($k);
            $l[] = $opt->step($g, $vals, $st, $k + 1, $data)->value;
        }
    }
    return [$l, array_map(fn($t) => flat($t), $vals)];
}

function toolkit_close(string $name, array $got, float $tol): void
{
    $ref = toolkit_ref()['runs'][$name];
    [$l, $final] = $got;
    close($l, $ref['losses'], $tol, "$name losses");
    foreach ($ref['final'] as $k => $v) close($final[$k], $v, $tol, "$name $k");
}

t('toolkit: SGD (plain, momentum with dampening and weight decay, Nesterov), Adam, AdamW, Lion, Adafactor: the trajectories of PyTorch\'s (Float64, 15 steps)', function () {
    toolkit_close('sgd', toolkit_run('sgd', new SGD(0.1)), 1e-10);
    toolkit_close('sgd_momentum', toolkit_run('sgd_momentum', new SGD(0.05, 0.9, 0.1, 1e-2)), 1e-10);
    toolkit_close('sgd_nesterov', toolkit_run('sgd_nesterov', new SGD(0.05, 0.9, 0.0, 0.0, true)), 1e-10);
    toolkit_close('adam', toolkit_run('adam', new Adam(1e-2, weightDecay: 1e-2)), 1e-10);
    toolkit_close('adamw', toolkit_run('adamw', new AdamW(1e-2, weightDecay: 1e-2)), 1e-10);
    toolkit_close('lion', toolkit_run('lion', new Lion(1e-3, weightDecay: 0.1)), 1e-10);
    toolkit_close('adafactor', toolkit_run('adafactor', new Adafactor(1e-2, weightDecay: 1e-2)), 1e-10);
});

t('toolkit: RMSprop (plain; centered with momentum and weight decay) and Adagrad (lr decay, weight decay, an initial accumulator): PyTorch\'s trajectories (Float64, 15 steps)', function () {
    toolkit_close('rmsprop', toolkit_run('rmsprop', new RMSprop(1e-2)), 1e-10);
    toolkit_close('rmsprop_centered', toolkit_run('rmsprop_centered', new RMSprop(5e-3, 0.9, weightDecay: 1e-2, momentum: 0.8, centered: true)), 1e-10);
    toolkit_close('adagrad', toolkit_run('adagrad', new Adagrad(5e-2, 0.01, 1e-2, 0.1)), 1e-10);
    $r = Skein\train\Optimizer::fromConfig(RMSprop::class, (new RMSprop(5e-3, momentum: 0.8, centered: true))->config());
    $a = Skein\train\Optimizer::fromConfig(Adagrad::class, (new Adagrad(5e-2, 0.01, initialAccumulatorValue: 0.1))->config());
    check($r->centered && $r->momentum == 0.8 && $a->lrDecay == 0.01 && $a->initialAccumulatorValue == 0.1, 'RMSprop and Adagrad from their config (a checkpoint\'s metadata)');
});

t('toolkit: gradient clipping by the global norm, schedules (linear warmup, cosine, warmup + cosine), gradient accumulation: PyTorch\'s trajectories', function () {
    $o = new AdamW(1e-2, weightDecay: 1e-2);
    $o->clipNorm = 0.05;
    toolkit_close('adamw_clip', toolkit_run('adamw_clip', $o), 1e-10);
    foreach (['sgd_linear' => Schedule::linear(0.1, 0.1, 1.0, 5), 'sgd_cosine' => Schedule::cosine(0.1, 15, 0.01), 'sgd_warmup_cosine' => Schedule::warmupCosine(0.1, 3, 15, 0.01)] as $n => $s) {
        $ref = toolkit_ref()['runs'][$n];
        close(array_map(fn($k) => $s->lr($k), range(0, 14)), $ref['lrs'], 1e-12, "$n rates");
        toolkit_close($n, toolkit_run($n, new SGD(0.1), $s), 1e-10);
    }
    toolkit_close('adamw', toolkit_run('adamw', new AdamW(1e-2, weightDecay: 1e-2), null, 2), 1e-10);   /* (two micro-batches: the same steps) */
    toolkit_close('adamw', toolkit_run('adamw', new AdamW(1e-2, weightDecay: 1e-2), null, 4), 1e-10);
});

t('toolkit: conv1d and conv2d (stride, padding, dilation) and their gradients: PyTorch\'s', function () {
    foreach (['conv1d', 'conv2d'] as $k) {
        $c = toolkit_ref()['conv'][$k];
        $xs = $k === 'conv1d' ? [2, 3, 11] : [2, 3, 9, 8];
        $ws = $k === 'conv1d' ? [4, 3, 3] : [5, 3, 3, 2];
        $x = new Input('x', DType::Float64, $xs); $w = new Input('w', DType::Float64, $ws); $b = new Input('b', DType::Float64, [$ws[0]]);
        $y = $k === 'conv1d' ? new Conv1d($x, $w, $b, 2, 1, 2) : new Conv2d($x, $w, $b, [2, 1], [1, 2], [1, 2]);
        check($y->shape->toArray() === $c['yshape'], "$k shape " . json_encode($y->shape->toArray()));
        $r = f64($c['r'], $c['yshape']);
        $g = Skein\grad(new Sum($y * $r), ['x' => $x, 'w' => $w, 'b' => $b]);
        $in = ['x' => f64($c['x'], $xs), 'w' => f64($c['w'], $ws), 'b' => f64($c['b'], [$ws[0]])];
        $out = Skein\internal\reference()->compute(new Graph(['y' => $y, 'gx' => $g['x'], 'gw' => $g['w'], 'gb' => $g['b']]), $in);
        foreach (['y', 'gx', 'gw', 'gb'] as $i => $n) close(flat($out[$i]), $c[$n], 1e-10, "$k $n");
    }
});

t('toolkit: initialisation (PyTorch\'s formulas: xavier, kaiming, nn.Linear\'s default) from Philox numbers: their bounds and moments; the same numbers for the same seed and offset', function () {
    $rng = new Skein\train\Rng(42);
    $w = flat(Skein\nn\init\xavier_uniform([256, 128], $rng));
    $a = sqrt(6.0 / 384);
    check(max($w) <= $a && min($w) >= -$a && max($w) > 0.98 * $a, 'xavier_uniform bound');
    $n = flat(Skein\nn\init\kaiming_normal([512, 256], $rng, 0.0, 'fan_in', 'relu'));
    $mean = array_sum($n) / count($n); $var = array_sum(array_map(fn($v) => ($v - $mean) ** 2, $n)) / count($n);
    close([$mean, sqrt($var)], [0.0, sqrt(2.0) / 16.0], 2e-3, 'kaiming_normal moments');
    [$lw, $lb] = Skein\nn\init\linear_weights(64, 32, $rng);
    check(max(array_map('abs', flat($lw))) <= 0.125 && max(array_map('abs', flat($lb))) <= 0.125, 'nn.Linear bounds');
    $r1 = new Skein\train\Rng(7, 100); $r2 = new Skein\train\Rng(7, 100);
    check(flat(Skein\nn\init\normal([33], $r1)) === flat(Skein\nn\init\normal([33], $r2)) && $r1->offset === 100 + Skein\random_blocks([33], 2), 'reproducible, the offset moved');
});

t('toolkit: dropout keeps each value with 1 - p and scales by 1 / (1 - p); its mask is the same on two runs of one seed and offset, another on the next step', function () {
    $rng = new Skein\train\Rng(3);
    $x = new Input('x', DType::Float32, [4000]);
    $g = new Graph(['y' => new Dropout($x, 0.25, $rng)]);
    $ones = F(array_fill(0, 4000, 1.0), [4000]);
    $a = flat(P()->compute($g, ['x' => $ones])[0]);
    $b = flat(P()->compute($g, ['x' => $ones])[0]);
    $rng->advance();
    $c = flat(P()->compute($g, ['x' => $ones])[0]);
    $kept = count(array_filter($a, fn($v) => $v > 0));
    check(abs($kept / 4000 - 0.75) < 0.03 && abs(max($a) - 1 / 0.75) < 1e-6, "kept $kept");
    check($a === $b && $a !== $c, 'the same mask for one offset, another after advance()');
});

/** the toy problem with dropout on the hidden layer, AdamW with clipping and warmup + cosine: $steps steps from $from (a Checkpoint, or the start) */
function toolkit_resumable(string $backend, int $from, int $steps, ?string $resume = null, ?string $save = null): array
{
    $r = toolkit_ref();
    if ($resume) {
        $c = Skein\train\Checkpoint::load($resume);
        [$vals, $st, $rng, $from] = [$c->values, $c->state, $c->rng(), $c->step];
    } else {
        $rng = new Skein\train\Rng(1234, 7);
        $vals = [];
        foreach ($r['shapes'] as $k => $sh) $vals[$k] = f64($r['init'][$k], $sh);
    }
    $p = [];
    foreach ($r['shapes'] as $k => $sh) $p[$k] = new Input($k, DType::Float64, $sh);
    $x = new Input('x', DType::Float64, [16, 6]); $y = new Input('y', DType::Float64, [16, 3]);
    $h = new Dropout(new Tanh(new Affine($x, $p['w1'], $p['b1'])), 0.2, $rng);
    $d = new Affine($h, $p['w2'], $p['b2']) - $y;
    $opt = new AdamW(1e-2, weightDecay: 1e-2);
    $opt->clipNorm = 0.5;
    /* (a resumed run: in a project under the default settings, the recorded ones added to the graph) */
    $opt->project = $pr = $resume ? new Skein\Project(backend: $backend) : new Skein\Project(prefer: 'accuracy', backend: $backend);
    $st ??= $opt->state($vals);
    $s = Schedule::warmupCosine(1e-2, 3, 12, 1e-3);
    $g = $opt->graph(new Mean($d * $d), $p);
    if ($resume) $pr->add($g, ...$c->settings());
    $data = ['x' => f64($r['x'], [16, 6]), 'y' => f64($r['y'], [16, 3])];
    $l = [];
    for ($k = $from; $k < $from + $steps; $k++) {
        $opt->lr = $s->lr($k);
        $l[] = $opt->step($g, $vals, $st, $k + 1, $data)->value;
        $rng->advance();
    }
    if ($save) Skein\train\Checkpoint::save($vals, $save, $from + $steps, $st, $rng, $opt, policy: end($pr->stats($g)['plans'])['policy']);
    return [$l, array_map(fn($t) => flat($t), $vals + $st), end($pr->stats($g)['plans'])['policy']];
}

t('toolkit: checkpoint save and resume (parameters, AdamW moments, step, Rng offset, the training graph\'s resolved policy, pinned on resume: safetensors with metadata): 12 steps == 6 + save + load + 6, bit for bit on the reference; on pjrt when loaded, within 1e-9 of the reference', function () {
    $f = sys_get_temp_dir() . '/skein-ckpt-' . getmypid() . '.safetensors';
    foreach (array_unique(['reference', ...(empty(Skein\backends()['pjrt']) ? [] : ['pjrt'])]) as $b) {
        [$l, $all] = toolkit_resumable($b, 0, 12);
        [$l1] = toolkit_resumable($b, 0, 6, null, $f);
        $c = Skein\train\Checkpoint::load($f);
        check($c->step === 6 && $c->metadata['optimizer'] === AdamW::class && json_decode($c->metadata['optimizer.config'], true)['clip_norm'] === 0.5 && $c->rng()->seed === 1234 && $c->rng()->offset === 7 + 6 * Skein\random_blocks([16, 8]), "$b metadata");
        $recorded = json_decode(Skein\train\Checkpoint::load($f)->metadata['policy'], true);
        [$l2, $all2, $resumedPolicy] = toolkit_resumable($b, 0, 6, $f);
        check($resumedPolicy === $recorded, "$b: resumed under the recorded policy " . json_encode($recorded));
        @unlink($f);
        if ($b === 'reference') {
            check([...$l1, ...$l2] === $l && $all2 === $all, 'reference: identical');
            $ref = [$l, $all];
        } else {
            close([...$l1, ...$l2], $ref[0], 1e-9, "$b losses (resumed) vs reference");
            foreach ($ref[1] as $k => $v) close($all2[$k], $v, 1e-9, "$b $k (resumed) vs reference");
            echo "     $b: resumed = uninterrupted " . (([...$l1, ...$l2] === $l && $all2 === $all) ? 'bit for bit' : 'within tolerance') . "\n";
        }
    }
});

t('toolkit: a GPT-2 transformer block (Skein\nn\transformer_block: layer_norm, linear, causal attention, the gelu-tanh MLP) and its gradients: PyTorch\'s', function () {
    $c = toolkit_ref()['block'];
    $x = new Input('x', DType::Float64, $c['shape']);
    $p = $in = [];
    foreach ($c['pshape'] as $n => $sh) { $p[$n] = new Input($n, DType::Float64, $sh); $in[$n] = f64($c['p'][$n], $sh); }
    $y = new TransformerBlock($x, $p, $c['heads']);
    $g = Skein\grad(new Sum($y * f64($c['r'], $c['shape'])), ['x' => $x] + $p);
    $out = Skein\internal\reference()->compute(new Graph(['y' => $y] + $g), ['x' => f64($c['x'], $c['shape'])] + $in);
    close(flat($out[0]), $c['y'], 1e-10, 'block y');
    close(flat($out[1]), $c['gx'], 1e-10, 'block grad x');
    foreach (array_keys($c['pshape']) as $i => $n) close(flat($out[$i + 2]), $c['g'][$n], 1e-10, "block grad $n");
});
