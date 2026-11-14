<?php
use Buffers\DType;
use Skein\Input;
use Skein\train\{Adam, AdamW, LossScaler, Lion, Optimizer, Parameters, Schedule, SGD, Trainer};
use function Skein\cross_entropy;
use function Skein\models\load;
use function Skein\train\next_token_batch;

function trainer_loss(): Closure
{
    return fn($out, $b) => cross_entropy($out['logits'], $b['targets']);
}

t('next_token_batch: tokens are all but the last, targets all but the first; a list of rows gives [B, T-1]', function () {
    $b = next_token_batch([5, 17, 3, 42]);
    check(flat($b['tokens']) === [5, 17, 3] && flat($b['targets']) === [17, 3, 42] && $b['tokens']->shape->toArray() === [3], json_encode(array_map('flat', $b)));
    $b = next_token_batch([[1, 2, 3], [4, 5, 6]]);
    check($b['tokens']->shape->toArray() === [2, 2] && flat($b['tokens']) === [1, 2, 4, 5] && flat($b['targets']) === [2, 3, 5, 6], json_encode(array_map('flat', $b)));
    $b = next_token_batch(I([1, 2, 3, 4, 5, 6], [2, 3]));
    check(flat($b['targets']) === [2, 3, 5, 6], 'from a Tensor');
});

t('optimizers: every setting is a named constructor argument (clipNorm too); fromConfig(config()) makes an equal optimizer', function () {
    foreach ([new AdamW(lr: 2e-3, weightDecay: 0.1, clipNorm: 1.0), new Adam(lr: 1e-3, beta2: 0.99, clipNorm: 0.5), new SGD(lr: 0.5, momentum: 0.9, nesterov: true, clipNorm: 2.0), new Lion(lr: 1e-4, clipNorm: 1.0)] as $o) {
        $c = Optimizer::fromConfig($o::class, json_decode(json_encode($o->config()), true));
        check($c::class === $o::class && $c->config() == $o->config(), $o::class . ': ' . json_encode([$o->config(), $c->config()]));
    }
    check((new SGD(momentum: 0.9, nesterov: true))->config()['nesterov'] === true, 'SGD saves nesterov');
    $s = Schedule::warmupCosine(peak: 1.0, warmup: 2, steps: 10, minFactor: 0.1);
    close([$s->lr(0), $s->lr(1), $s->lr(2), $s->lr(10)], [0.0, 0.5, 1.0, 0.1], 1e-9, 'warmup from 0, peak, floor');
});

t('models: parameters() of an inference model is an error that names trainable(); trainable() is a copy whose parameters() are every weight', function () {
    $m = load(__DIR__ . '/data/llama-tiny');
    try { $m->parameters(); check(false, 'no error'); } catch (LogicException $e) { check(str_contains($e->getMessage(), 'trainable()'), $e->getMessage()); }
    $t = $m->trainable();
    check($t !== $m && $t->trainable() === $t, 'a copy, made once');
    check(count($t->parameters()) === 11, count($t->parameters()) . ' parameters');
    $b = $m->trainable(DType::BFloat16);
    check(array_values($b->parameters())[0]->dtype === DType::Float32, 'narrower compute: Float32 master weights');
});

t('Trainer (reference backend): the loss falls; save() and resume() continue with the same weights, optimizer state, step and settings', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]);
    $t = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
        schedule: Schedule::warmupCosine(peak: 1e-2, warmup: 2, steps: 20), backend: 'reference');
    check($t->precision === DType::Float32 && $t->lossScaler === null && $t->devices() === ['reference'], 'reference: Float32, no loss scaling');
    $l = [];
    for ($k = 0; $k < 10; $k++) $l[] = $t->step($batch);
    check($l[9] < 0.5 * $l[0] && $t->steps === 10, 'loss ' . json_encode($l));
    $tmp = sys_get_temp_dir() . '/trainer-test-' . getmypid();
    $t->save($tmp);
    $r = Trainer::resume($tmp, loss: trainer_loss(), schedule: Schedule::warmupCosine(peak: 1e-2, warmup: 2, steps: 20), backend: 'reference');
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    check($r->steps === 10 && $r->optimizer instanceof AdamW && $r->optimizer->clipNorm === 1.0 && $r->optimizer->weightDecay === 1e-2, 'step and settings');
    $a = $t->step($batch); $b = $r->step($batch);
    close([$b], [$a], 1e-6, 'the next step on both');
    $a = $t->step($batch); $b = $r->step($batch);
    close([$b], [$a], 1e-6, 'and the one after (the optimizer state too)');
});

t('Trainer: overrides by named argument (precision, lossScaling); a [B, T] batch; Float16 brings a loss scaler that survives resume()', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $t = new Trainer(load($dir), loss: trainer_loss(), precision: DType::Float16, backend: 'reference');
    check($t->precision === DType::Float16 && $t->lossScaler instanceof LossScaler, 'Float16: a loss scaler');
    check(array_values($t->model->parameters())[0]->dtype === DType::Float32, 'Float32 master weights');
    $t2 = new Trainer(load($dir), loss: trainer_loss(), precision: DType::Float16, lossScaling: false, backend: 'reference');
    check($t2->lossScaler === null, 'lossScaling: false');
    $batch = next_token_batch([[5, 17, 3, 42, 8], [99, 1, 23, 7, 64]]);
    $l = [];
    for ($k = 0; $k < 8; $k++) $l[] = $t->step($batch);
    check($l[7] < $l[0], 'Float16 [B, T]: ' . json_encode($l));
    $tmp = sys_get_temp_dir() . '/trainer-test-' . getmypid();
    $t->save($tmp);
    $r = Trainer::resume($tmp, loss: trainer_loss(), backend: 'reference');
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    check($r->precision === DType::Float16 && $r->lossScaler?->scale === $t->lossScaler->scale, 'precision and loss scale restored');
});

t('Trainer (default: every ggml device, placed): the loss falls as on the reference backend', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml plugin)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23]);
    $t = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0));
    $l = [];
    for ($k = 0; $k < 20; $k++) $l[] = $t->step($batch);
    check($l[19] < 0.2 * $l[0], $t->precision->name . ' on ' . implode(', ', $t->devices()) . ': ' . json_encode($l));
});
