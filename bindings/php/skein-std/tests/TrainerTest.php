<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\Input;
use Skein\train\{Adam, AdamW, LossScaler, Lion, Optimizer, Parameters, Schedule, SGD, Trainer};
use function Skein\models\load;
use function Skein\text\next_token_batch;
use Skein\{Add, CrossEntropy, Sum, Tanh};

function trainer_loss(): Closure
{
    return fn($out, $b) => new CrossEntropy($out['logits'], $b['targets']);
}

t('Skein\\text\\next_token_batch: tokens are all but the last, targets all but the first; a list of rows gives [B, T-1]', function () {
    $b = next_token_batch([5, 17, 3, 42]);
    check(flat($b['tokens']) === [5, 17, 3] && flat($b['targets']) === [17, 3, 42] && $b['tokens']->shape->toArray() === [3], json_encode(array_map('flat', $b)));
    $b = next_token_batch([[1, 2, 3], [4, 5, 6]]);
    check($b['tokens']->shape->toArray() === [2, 2] && flat($b['tokens']) === [1, 2, 4, 5] && flat($b['targets']) === [2, 3, 5, 6], json_encode(array_map('flat', $b)));
    $b = next_token_batch(I([1, 2, 3, 4, 5, 6], [2, 3]));
    check(flat($b['targets']) === [2, 3, 5, 6], 'from a Tensor');
});

t('Trainer with an Expression (a classifier of two moons built from layers, no language model): the loss falls, the points end on the right side; save() and resume() of an Expression', function () {
    $data = Skein\data\two_moons(n: 200, noise: 0.1, seed: 1);
    check($data['points']->shape->toArray() === [200, 2] && $data['labels']->dtype === DType::Int64 && array_sum($data['labels']->toArray()) === 100, 'two moons: 100 of each');
    $make = function () {
        $rng = new Skein\train\Rng(seed: 7);
        $l1 = new Skein\nn\Linear(2, 16, 'points', rng: $rng, name: 'l1');
        return new Skein\nn\Linear(16, 2, new Tanh($l1), rng: $rng, name: 'l2');
    };
    $loss = fn($scores, $b) => new CrossEntropy($scores, $b['labels']);
    $m = $make();
    $t = new Trainer($m, loss: $loss, optimizer: new AdamW(lr: 0.05), backend: 'reference', project: P());
    check(array_keys($t->parameters) === ['l2.weight', 'l2.bias', 'l1.weight', 'l1.bias'], 'found by walking: ' . json_encode(array_keys($t->parameters)));
    $l = [];
    for ($k = 0; $k < 150; $k++) $l[] = $t->step($data)->value;
    check($l[149] < 0.1 * $l[0], 'loss ' . json_encode([$l[0], $l[149]]));
    $s = P()->compute($m, ['points' => $data['points']])->toArray();
    $right = 0;
    foreach ($data['labels']->toArray() as $i => $y) $right += (int)(($s[$i][1] > $s[$i][0]) === ($y === 1));
    check($right >= 196, "$right of 200 right");
    $tmp = sys_get_temp_dir() . '/trainer-model-' . getmypid();
    $t->save($tmp);
    $r = Trainer::resume($tmp, loss: $loss, model: $make(), backend: 'reference', project: P());
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    close([$r->step($data)->value], [$t->step($data)->value], 1e-6, 'the next step after resume()');
    /* layers not named and not held by properties: the outer one's by its properties, the one inside it by position (round 58: no "weight#2") */
    $u = new Trainer(new Skein\nn\Linear(16, 2, new Tanh(new Skein\nn\Linear(2, 16, 'points'))), loss: $loss, backend: 'reference', project: P());
    check(array_keys($u->parameters) === ['weight', 'bias', 'parameter.0', 'parameter.1'], json_encode(array_keys($u->parameters)));
    $u->step($data);
    $u->save($tmp);
    check(is_file("$tmp/model.safetensors") || glob("$tmp/*") !== [], 'saved');
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    /* two Parameters given one name: an error that says what to do */
    try { new Trainer(new Add(new Skein\nn\Linear(2, 2, 'p', name: 'fc'), new Skein\nn\Linear(2, 2, 'q', name: 'fc')), loss: $loss, backend: 'reference', project: P()); check(false, 'no error'); }
    catch (ValueError $e) { check(str_contains($e->getMessage(), "two Parameters are named 'fc.weight'"), $e->getMessage()); }
});

t('optimizers: every setting is a named constructor argument (clipNorm too); fromConfig(config()) makes an equal optimizer', function () {
    foreach ([new AdamW(lr: 2e-3, weightDecay: 0.1, clipNorm: 1.0), new Adam(lr: 1e-3, beta2: 0.99, clipNorm: 0.5), new SGD(lr: 0.5, momentum: 0.9, nesterov: true, clipNorm: 2.0), new Lion(lr: 1e-4, clipNorm: 1.0)] as $o) {
        $c = Optimizer::fromConfig($o::class, json_decode(json_encode($o->config()), true));
        check($c::class === $o::class && $c->config() == $o->config(), $o::class . ': ' . json_encode([$o->config(), $c->config()]));
    }
    check((new SGD(momentum: 0.9, nesterov: true))->config()['nesterov'] === true, 'SGD saves nesterov');
    $s = Schedule::warmupCosine(lr: 2.0, warmup: 2, steps: 10, minLr: 0.2);
    close([$s->lr(0), $s->lr(1), $s->lr(2), $s->lr(10)], [0.0, 1.0, 2.0, 0.2], 1e-9, 'warmup from 0, peak, floor');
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
        schedule: Schedule::warmupCosine(lr: 1e-2, warmup: 2, steps: 20), backend: 'reference', project: P());
    check($t->precision === DType::Float32 && $t->lossScaler === null && $t->devices() === ['reference'], 'reference: Float32, no loss scaling');
    $l = [];
    for ($k = 0; $k < 10; $k++) $l[] = $t->step($batch)->value;
    check($l[9] < 0.5 * $l[0] && $t->steps === 10, 'loss ' . json_encode($l));
    $tmp = sys_get_temp_dir() . '/trainer-test-' . getmypid();
    $t->save($tmp);
    $r = Trainer::resume($tmp, loss: trainer_loss(), schedule: Schedule::warmupCosine(lr: 1e-2, warmup: 2, steps: 20), backend: 'reference', project: P());
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    check($r->steps === 10 && $r->optimizer instanceof AdamW && $r->optimizer->clipNorm === 1.0 && $r->optimizer->weightDecay === 1e-2, 'step and settings');
    $a = $t->step($batch)->value; $b = $r->step($batch)->value;
    close([$b], [$a], 1e-6, 'the next step on both');
    $a = $t->step($batch)->value; $b = $r->step($batch)->value;
    close([$b], [$a], 1e-6, 'and the one after (the optimizer state too)');
});

t('Trainer: a step returns the loss before its update and changes the weights, so a second step on the same batch has another loss; a step the loss scaler skips (its gradients overflowed) changes nothing, and does not count as a step of the optimizer: the first update after skipped steps is the update of a run without them (AdamW\'s bias correction)', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 7, 64]);
    $snap = fn(Trainer $t) => array_map(fn($v) => $v->toArray(), $t->values());
    $t = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), precision: DType::Float32, backend: 'reference', project: P());
    $w0 = $snap($t);
    $l1 = $t->step($batch)->value;
    $w1 = $snap($t);
    $l2 = $t->step($batch)->value;
    check($w1 !== $w0 && $l2 < $l1, "Float32: the weights change, the loss falls: $l1, $l2");
    $f16 = fn(float $scale) => new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), precision: DType::Float16, lossScaling: new LossScaler($scale), backend: 'reference', project: P());
    $a = $f16(2.0 ** 30);   /* (far too large: the first steps overflow) */
    $w = $snap($a);
    $losses = [];
    while ($a->lossScaler->skipped === count($losses) && count($losses) < 20) {
        $losses[] = $a->step($batch)->value;
        if ($a->lossScaler->skipped === count($losses)) check($snap($a) === $w, 'a skipped step leaves the weights');
    }
    $skipped = $a->lossScaler->skipped;
    check($skipped >= 1 && $skipped < 20 && $snap($a) !== $w, "$skipped steps skipped, then an update");
    check(count(array_unique($losses)) === 1, 'the skipped steps\' losses are the first\'s: ' . json_encode($losses));
    $b = $f16($a->lossScaler->scale);   /* (the scale of $a's first update: the same gradients) */
    $b->step($batch);
    check($b->lossScaler->skipped === 0 && $snap($a) === $snap($b), "the first update after $skipped skipped steps is a first update");
    check($a->step($batch)->value < $losses[0], 'and the loss falls');
});

t('Trainer: overrides by named argument (precision, lossScaling); a [B, T] batch; Float16 brings a loss scaler that survives resume()', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $t = new Trainer(load($dir), loss: trainer_loss(), precision: DType::Float16, backend: 'reference', project: P());
    check($t->precision === DType::Float16 && $t->lossScaler instanceof LossScaler, 'Float16: a loss scaler');
    check(array_values($t->model->parameters())[0]->dtype === DType::Float32, 'Float32 master weights');
    $t2 = new Trainer(load($dir), loss: trainer_loss(), precision: DType::Float16, lossScaling: false, backend: 'reference', project: P());
    check($t2->lossScaler === null, 'lossScaling: false');
    $batch = next_token_batch([[5, 17, 3, 42, 8], [99, 1, 23, 7, 64]]);
    $l = [];
    for ($k = 0; $k < 8; $k++) $l[] = $t->step($batch)->value;
    check($l[7] < $l[0], 'Float16 [B, T]: ' . json_encode($l));
    $tmp = sys_get_temp_dir() . '/trainer-test-' . getmypid();
    $t->save($tmp);
    $r = Trainer::resume($tmp, loss: trainer_loss(), backend: 'reference', project: P());
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
    check($r->precision === DType::Float16 && $r->lossScaler?->scale === $t->lossScaler->scale, 'precision and loss scale restored');
});

t('Trainer (default: every ggml device, placed): the loss falls as on the reference backend', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml plugin)\n"; return; }
    $dir = __DIR__ . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23]);
    $t = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0), project: P());
    $l = [];
    for ($k = 0; $k < 20; $k++) $l[] = $t->step($batch)->value;
    check($l[19] < 0.2 * $l[0], $t->precision->name . ' on ' . implode(', ', $t->devices()) . ': ' . json_encode($l));
});

t('Trainer: activation checkpointing (checkpointLayers): the same losses on and off; automatic: off where the step fits, and placement() says so, on where it does not (and the error says what to do); an Expression without it: an error', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]);
    $l = [];
    foreach ([false, true] as $ck) {
        $t = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), backend: 'reference', checkpointLayers: $ck, project: P());
        for ($k = 0; $k < 3; $k++) $l[(int)$ck][] = $t->step($batch)->value;
        check($t->model->checkpointLayers === $ck, 'as asked');
    }
    close($l[1], $l[0], 1e-6, 'losses with and without');
    $m = new Skein\Parameter(I([1], [1], DType::Float32), 'w') * 2.0;
    try { (new Trainer($m, loss: fn($o, $b) => new Sum($o), backend: 'reference', checkpointLayers: true, project: P()))->step(['x' => I([1], [1], DType::Float32)]); check(false, 'no error'); }
    catch (LogicException $e) { check(str_contains($e->getMessage(), 'no activation checkpointing'), $e->getMessage()); }
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu || !in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) { echo "     (automatic: skipped, it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $devs = ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'];
    // (memory limits are guidance) a cap below what stays (weights, the optimizer's state) is refused, whatever checkpointing does
    $tight = new Trainer(load($dir), loss: trainer_loss(), devices: [$devs[0] => '1K', $devs[1] => '1K'], project: P());
    try { $tight->step($batch); check(false, 'no error'); }
    catch (RuntimeException $e) { check($tight->model->checkpointLayers && str_contains($e->getMessage(), 'does not fit') && str_contains($e->getMessage(), 'To make it fit: fewer tokens per batch, activation checkpointing is on already, or another device'), $e->getMessage()); }
    $roomy = new Trainer(load($dir), loss: trainer_loss(), devices: $devs, project: P());
    $roomy->step($batch);
    $ex = implode("\n", $roomy->placement()['explain']);
    check(!$roomy->model->checkpointLayers && str_contains($ex, 'Activation checkpointing is off: the step fits the devices'), $ex);
});

t('Trainer (compiler round 9): a checkpointed step with the CPU listed beside a GPU runs on the GPU alone where its plan fits there. The whole step was never laid out on the card when the backend\'s check of its operations gave no figure (a loop it decomposes: the checkpointed layers\' scan), so the first filter\'s figure put the embedding\'s AdamW on the CPU: qwen3-0.6b at 2048 tokens, 4.9 s a step against 0.47 s', function () {
    $dir = getenv('SMOL_DIR') ?: '';
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if ($dir === '' || !is_dir($dir) || !$gpu || !in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) { echo "     (skipped: it needs SMOL_DIR (smollm2-135m), a GPU and the CPU of the ggml plugin)\n"; return; }
    $row = []; for ($i = 0; $i <= 256; $i++) $row[] = ($i * 7 + 3) % 100;
    $batch = next_token_batch($row);
    /* (compiler 4) the generated kernels refused (the test hook SKEIN_TEST_KERNEL_COST: every kernel measured slower than its operations): the
     * tied embedding's gradient sum is then no kernel, and the case does not depend on a close measurement (723 against 731 us one process, 797
     * against 730 the next). It failed in every process where that kernel lost: the placement with the CPU listed prepared its whole-step
     * candidate while the plan in hand was a split, folded it as a placed stage (the causal mask made in each of 30 layers), and laid it out in
     * 1079 MiB where the one-device plan took 715 */
    $was = getenv('SKEIN_TEST_KERNEL_COST');
    putenv('SKEIN_TEST_KERNEL_COST=1000 1');
    // what the step's plan holds on the card alone, before any run measured it: state, the plan's own layout, the backend's workspace
    $one = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-4), devices: ["ggml:$gpu[0]"], checkpointLayers: true, project: P());
    $l1 = $one->step($batch)->value;
    $st = $one->placement()['stages'];
    check(count($st) === 1, 'one stage on the card alone: ' . count($st));
    $need = $st[0]['state'] + $st[0]['temporary_guess'] + $st[0]['workspace'];
    unset($one);
    // the same step with the CPU listed and a budget on the card a little above that: all of it on the card, the same loss
    $two = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-4), devices: ["ggml:$gpu[0]" => (string)($need + (64 << 20)), 'ggml:ggml-cpu:0' => '32G'], checkpointLayers: true, project: P());
    $l2 = $two->step($batch)->value;
    $p = $two->placement();
    $cpu = array_values(array_filter($p['stages'], fn($s) => $s['target'] !== "ggml:$gpu[0]"));
    putenv($was === false ? 'SKEIN_TEST_KERNEL_COST' : "SKEIN_TEST_KERNEL_COST=$was");
    check(!$cpu, 'stages off the card: ' . json_encode(array_map(fn($s) => [$s['target'], $s['operations']], $cpu)) . '; ' . implode(' ', array_slice($p['explain'], 0, 1)));
    if (!$cpu) check($p['stages'][0]['temporary'] === $st[0]['temporary'], 'the whole step laid out as on the card alone: ' . $p['stages'][0]['temporary'] . ' against ' . $st[0]['temporary']);
    close([$l2], [$l1], 1e-3, 'the loss with the CPU listed');
});

t('Trainer on one GPU (widen round 5): the Parameters and the optimizer\'s state stay in its memory between steps (in host memory they went to the device and back with every step), with the losses of the reference backend', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: no GPU of the ggml plugin)\n"; return; }
    $host = fn(array $ts) => array_keys(array_filter($ts, fn($v) => $v->buffer->device->hostAccessible && !Skein\resident($v)));
    $data = Skein\data\two_moons(n: 64, noise: 0.1, seed: 1);
    $l = [];
    foreach (['reference', 'gpu'] as $where) {
        $rng = new Skein\train\Rng(seed: 7);
        $m = new Skein\nn\Linear(16, 2, new Tanh(new Skein\nn\Linear(2, 16, 'points', rng: $rng, name: 'l1')), rng: $rng, name: 'l2');
        $t = new Trainer($m, ...['loss' => fn($s, $b) => new CrossEntropy($s, $b['labels']), 'optimizer' => new AdamW(lr: 0.05), 'project' => P()]
            + ($where === 'reference' ? ['backend' => 'reference'] : ['devices' => ["ggml:$gpu[0]"]]));
        for ($k = 0; $k < 5; $k++) $l[$where][] = $t->step($data)->value;
        if ($where === 'gpu') {
            check(!$host($t->values()), 'the Parameters in host memory: ' . json_encode($host($t->values())));
            check(!$host((fn() => $this->state)->call($t)), 'the state in host memory: ' . json_encode($host((fn() => $this->state)->call($t))));
        }
    }
    close($l['gpu'], $l['reference'], 1e-4, 'the losses on the GPU and on the reference backend');
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), precision: DType::Float32, devices: ["ggml:$gpu[0]"], project: P());
    $t->step(next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]));
    check(!$host($t->values()) && !$host((fn() => $this->state)->call($t)), 'a CausalLM: ' . json_encode([$host($t->values()), $host((fn() => $this->state)->call($t))]));
    /* (fixes round) one device is a placement too: the step was measured (before, the one-device shortcut left the plan's temporary memory the guess) */
    $st = $t->placement()['stages'];
    check(count($st) === 1 && $st[0]['temporary_source'] === 'measured', 'a one-device Trainer\'s plan after a step: ' . json_encode(array_column($st, 'temporary_source')));
});

/** (the chess session's model, small) causal transformer blocks over one token per board: each board 850 numbers through one Linear, 4096 logits at every board */
final class PlacedNet extends Skein\Expression
{
    public function __construct(Skein\Expression $x, int $t, int $d, int $layers)
    {
        $rng = new Skein\train\Rng(seed: 5);
        $board = new Skein\nn\Linear(850, $d, $x, rng: $rng, name: 'board');
        $pos = new Skein\Parameter(Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 0.02, range(1, $t * $d))))->view(DType::Float32, [1, $t, $d]), 'pos');
        $h = $board + $pos;
        for ($i = 0; $i < $layers; $i++) $h = new Skein\nn\TransformerBlock($d, intdiv($d, 32), $h, hidden: 4 * $d, causal: true, activation: 'gelu', name: "blocks.$i");
        parent::__construct(new Skein\nn\Linear($d, 512, new Skein\nn\LayerNorm($d, $h, name: 'ln'), rng: $rng, name: 'head'));
    }
    /** a batch of $n games of $t boards (32 ones among each board's 850 numbers) and the move after each */
    public static function batch(int $n, int $t, int $seed): array
    {
        mt_srand($seed);
        $boards = '';
        for ($i = 0; $i < $n * $t; $i++) { $row = array_fill(0, 850, 0.0); for ($k = 0; $k < 32; $k++) $row[mt_rand(0, 849)] = 1.0; $boards .= pack('g*', ...$row); }
        $moves = pack('q*', ...array_map(fn() => mt_rand(0, 511), range(1, $n * $t)));
        return ['boards' => Buffers\Buffer::fromString($boards)->view(DType::Float32, [$n, $t, 850]), 'moves' => Buffers\Buffer::fromString($moves)->view(DType::Int64, [$n, $t])];
    }
}

t('a Trainer on one GPU whose Parameters and optimizer state are in host memory (loaded, or made there): libskein makes them resident, and the steps after that cross the link with next to nothing of them, as one program of one stage (a step through the placement\'s general path copied every weight and moment up and its outputs back down, with every step: 93 ms against 19 ms on the chess model)', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: no GPU of the ggml plugin)\n"; return; }
    [$n, $tt] = [8, 16];
    $t = new Trainer(new PlacedNet(new Input('boards', DType::Float32, [$n, $tt, 850]), $tt, 128, 2), loss: fn($o, $b) => new CrossEntropy($o, $b['moves']), optimizer: new AdamW(lr: 1e-3), devices: ["ggml:$gpu[0]"], project: P());
    $data = PlacedNet::batch($n, $tt, 1);
    $host = fn(Buffers\Tensor $v) => $v->to(Buffers\CpuDevice::get());
    foreach ($t->parameters as $p) $p->value = $host($p->value);   // (back in host memory: what the Trainer no longer moves)
    $state = (fn() => $this->state)->call($t);
    foreach ($state as $k => $v) $state[$k] = $host($v);
    (fn() => $this->state = $state)->call($t);
    for ($i = 0; $i < 8; $i++) $t->step($data);
    $at = $t->placement()['handover'];
    for ($i = 0; $i < 4; $i++) $t->step($data);
    $now = $t->placement()['handover'];
    $per = ($now['host_device_bytes_per_run'] * $now['runs'] - $at['host_device_bytes_per_run'] * $at['runs']) / ($now['runs'] - $at['runs']);
    $weights = 4 * array_sum(array_map(fn($p) => array_product($p->value->shape->toArray()), $t->parameters));
    $whole = 0;
    $find = function ($a) use (&$find, &$whole) { foreach ($a as $k => $v) { if ($k === 'whole_program_runs') $whole += $v; elseif (is_array($v)) $find($v); } };
    $find($t->project->stats((fn() => end($this->graphs))->call($t)));
    echo sprintf('     (per step %.0f bytes across the link, Parameters %.0f; %d runs as one program of 12)', $per, $weights, $whole), "\n";
    check($per < 0.05 * $weights, sprintf('bytes across the link per step after eight steps: %.0f, the Parameters %.0f', $per, $weights));
    check($whole >= 8, "runs of the step as one program of one stage: $whole of 12");
});

t('Trainer::resume() on one GPU: the Parameters (or a CausalLM\'s weights) and the optimizer\'s state are in the device\'s memory as before save(), and stay there through the steps after it (the checkpoint\'s numbers were put in host memory, and went up and down with every step: 94 to 128 ms/step on a chess model)', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: no GPU of the ggml plugin)\n"; return; }
    $host = fn(array $ts) => array_keys(array_filter($ts, fn($v) => $v->buffer->device->hostAccessible && !Skein\resident($v)));
    // (what libskein leaves on the host by itself is what costs next to nothing to cross: the share of the bytes in host memory is what is checked)
    $bytes = fn(array $ts) => array_sum(array_map(fn($v) => 4 * array_product($v->shape->toArray()), $ts));
    $share = fn(array $ts) => $bytes($ts) ? $bytes(array_intersect_key($ts, array_flip($host($ts)))) / $bytes($ts) : 0.0;
    $state = fn(Trainer $t) => (fn() => $this->state)->call($t);
    $dir = sys_get_temp_dir() . '/skein-resume-gpu-' . getmypid();
    $loss = ['loss' => fn($s, $b) => new CrossEntropy($s, $b['labels'])];
    $data = Skein\data\two_moons(n: 64, noise: 0.1, seed: 1);
    $rng = new Skein\train\Rng(seed: 7);
    $m = new Skein\nn\Linear(1024, 2, new Tanh(new Skein\nn\Linear(1024, 1024, new Tanh(new Skein\nn\Linear(2, 1024, 'points', rng: $rng, name: 'l1')), rng: $rng, name: 'l2')), rng: $rng, name: 'l3');
    $a = new Trainer($m, ...$loss + ['optimizer' => new AdamW(lr: 0.05), 'devices' => ["ggml:$gpu[0]"], 'project' => P()]);
    $a->step($data); $a->step($data);
    $a->save($dir);
    $rng = new Skein\train\Rng(seed: 7);
    $m = new Skein\nn\Linear(1024, 2, new Tanh(new Skein\nn\Linear(1024, 1024, new Tanh(new Skein\nn\Linear(2, 1024, 'points', rng: $rng, name: 'l1')), rng: $rng, name: 'l2')), rng: $rng, name: 'l3');
    $b = Trainer::resume($dir, $loss['loss'], $m, devices: ["ggml:$gpu[0]"], project: P());
    // (loaded into host memory: nothing moves them; libskein makes them resident on the device once the steps have shown they cross the link every time)
    for ($i = 0; $i < 6; $i++) $b->step($data);
    check($share($b->values()) < 0.02 && $share($state($b)) < 0.02, 'after resume() and six steps, the share of the bytes in host memory: ' . json_encode([$share($b->values()), $share($state($b)), $host($b->values()), $host($state($b))]));
    $c = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), precision: DType::Float32, devices: ["ggml:$gpu[0]"], project: P());
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]);
    $c->step($batch);
    $c->save("$dir/lm");
    $d = Trainer::resume("$dir/lm", trainer_loss(), devices: ["ggml:$gpu[0]"], project: P());
    // the same run without resume(): $c goes on from the step it saved, $d resumed from it
    $ms = [];
    for ($i = 0; $i < 6; $i++) { $t0 = hrtime(true); $d->step($batch)->value; $ms[] = (hrtime(true) - $t0) / 1e6; }
    for ($i = 0; $i < 6; $i++) $c->step($batch);
    // (llama-tiny's weights cost next to nothing to cross: by the measured rule they may stay on the host, or be made resident)
    check($share($d->values()) < 0.02, 'a CausalLM after resume() and six steps: the share of its weights in host memory ' . $share($d->values()) . ' (made on the device as a Trainer made them, not left in the checkpoint\'s host memory)');
    check(abs($d->lastLoss->value - $c->lastLoss->value) <= 1e-3 * max(1.0, abs($c->lastLoss->value)), 'a CausalLM after resume() and six steps: loss ' . json_encode($d->lastLoss->value) . ' against the run that was not resumed: ' . json_encode($c->lastLoss->value));
    // no step after the first steady one (the second) takes more than 4 times as long, plus 20 ms for the clock's noise: a tensor going up and down the link every step, or back again after being made resident, would show
    check(max(array_slice($ms, 2)) <= 4 * $ms[1] + 20, 'step times (ms) after resume(): ' . json_encode(array_map(fn($x) => round($x, 1), $ms)));
    array_map('unlink', array_filter(array_merge(glob("$dir/lm/*") ?: [], glob("$dir/*") ?: []), 'is_file'));
    @rmdir("$dir/lm"); @rmdir($dir);
});

t('Trainer in Float16 on a GPU (widen round 6): activation checkpointing changes the losses only within Float16\'s rounding, under prefer \'speed\' and \'accuracy\'. It decides which values a layer keeps for the backward pass, and so where the plugin rounds to Float16 (a value kept is rounded; one read once may be read as computed: ggml\'s GLU, under fused kernels). Round 5 saw 12.28 against 11.98 after 13 AdamW steps of SmolLM2; one step\'s gradients with and without differ by 0.6% at most, each as far from Float32\'s (2.6% to 2.7% for the embedding) as the other', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!$gpu) { echo "     (skipped: it needs a GPU of the ggml plugin)\n"; return; }
    $data = next_token_batch([[5, 17, 3, 42, 8, 99, 1, 23, 5, 61, 7, 14, 88, 2, 40, 9, 33], [9, 33, 2, 71, 6, 18, 4, 50, 12, 3, 27, 81, 5, 44, 19, 60, 8]]);
    foreach (['accuracy', 'speed'] as $prefer) {
        $l = [];
        foreach ([false, true] as $ck) {
            $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2), precision: DType::Float16, devices: ["ggml:$gpu[0]"],
                checkpointLayers: $ck, project: new Skein\Project(prefer: $prefer));
            for ($k = 0; $k < 4; $k++) $l[(int)$ck][] = $t->step($data)->value;
        }
        close([$l[1][0]], [$l[0][0]], 1e-5, "prefer $prefer, the first step");
        close($l[1], $l[0], 5e-3, "prefer $prefer");
    }
});

t('Trainer (widen round 6; round 14: BF16 autocast the default): a Float32 step computes at matmulPrecision \'medium\' unless the project or the settings say otherwise (\'high\', the opt-out, in the settings; a prefer\'s own: \'balance\' \'high\', \'accuracy\' \'highest\'); a half-precision Trainer keeps the project\'s default', function () {
    $data = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]);
    $prec = function (Trainer $t) { $g = (fn() => end($this->graphs))->call($t); return $t->project->settings($g)['matmul_precision']['value'] ?? null; };
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::Float32, backend: 'reference', project: new Skein\Project());
    $t->step($data);
    check($prec($t) === 'medium', 'Float32: ' . json_encode($prec($t)));
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::Float32, backend: 'reference', project: new Skein\Project(), settings: ['matmulPrecision' => 'high']);
    $t->step($data);
    check($prec($t) === 'high', 'the opt-out: ' . json_encode($prec($t)));
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::Float32, backend: 'reference', project: new Skein\Project(prefer: 'accuracy'));
    $t->step($data);
    check($prec($t) === 'highest', 'prefer accuracy: ' . json_encode($prec($t)));   // (bl-num: its table's 'highest', Float32 products; it was 'high', TF32)
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::Float32, backend: 'reference', project: new Skein\Project(prefer: 'balance'));
    $t->step($data);
    check($prec($t) === 'high', 'prefer balance: ' . json_encode($prec($t)));
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::Float32, backend: 'reference', project: new Skein\Project(matmulPrecision: 'highest'));
    $t->step($data);
    check($prec($t) === 'highest', "the project's own: " . json_encode($prec($t)));
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), loss: trainer_loss(), precision: DType::BFloat16, backend: 'reference', project: new Skein\Project());
    $t->step($data);
    check($prec($t) !== 'high', 'BFloat16: ' . json_encode($prec($t)));
});

t('Trainer on one device keeps its backend options (widen round 7: they were dropped when devices named one device)', function () {
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), trainer_loss(), devices: ['ggml:ggml-cpu:0'], options: ['attention_grad_kernel' => 'off'], precision: DType::Float32, project: P());
    $o = (new ReflectionProperty(Trainer::class, 'options'))->getValue($t);
    check(($o['attention_grad_kernel'] ?? null) === 'off' && ($o['devices'] ?? null) === ['ggml:ggml-cpu:0'], json_encode($o));   /* (one device is a placement of one: its options carry 'devices') */
});

t('Trainer on ggml-cpu alone keeps a CausalLM\'s values and the optimizer\'s state there (widen round 10: they were made on the first GPU and stayed there, the devices compared by class; a step given ggml-cpu alone failed with "no memory on ggml-cuda:0")', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu:0)\n"; return; }
    $t = new Trainer(load(__DIR__ . '/data/llama-tiny'), trainer_loss(), optimizer: new AdamW(lr: 1e-2), devices: ['ggml:ggml-cpu:0'], precision: DType::Float32, project: P());
    $state = (new ReflectionProperty(Trainer::class, 'state'))->getValue($t);
    $where = fn(array $ts) => array_keys(array_filter($ts, fn($v) => (Skein\resident($v) || !$v->buffer->device->hostAccessible) && $v->buffer->device->name !== 'ggml-cpu:0'));
    check(!$where($t->values()) && !$where($state), 'on a device: ' . implode(', ', array_slice(array_merge($where($t->values()), $where($state)), 0, 4)));
    $loss = $t->step(next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]))->value;
    check(is_finite($loss) && !$where($t->values()), "loss $loss");
});

t('Trainer on one device (widen round 6): placement() gives the plan of the one-device placement (it threw: "the graph\'s backend options list no \'devices\'"), on a GPU and on the reference backend', function () {
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    $data = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5]);
    foreach ($gpu ? ['gpu' => ['devices' => ["ggml:$gpu[0]"]], 'reference' => ['backend' => 'reference']] : ['reference' => ['backend' => 'reference']] as $where => $a) {
        $t = new Trainer(...[load(__DIR__ . '/data/llama-tiny'), trainer_loss()] + $a + ['precision' => DType::Float32, 'project' => P()]);
        $t->step($data);
        $p = $t->placement();
        $st = $p['stages'] ?? [];
        check(count($st) === 1 && $st[0]['target'] === ($where === 'gpu' ? "ggml:$gpu[0]" : 'reference:cpu') && $st[0]['state'] > 0 && $st[0]['activations'] > 0, "$where: " . json_encode(array_map(fn($s) => array_diff_key($s, ['op_counts' => 1]), $st)));
        check(str_contains(implode("\n", $p['explain']), 'Training precision'), "$where: explain " . json_encode($p['explain']));
    }
});

t('Trainer (compiler round 2): BFloat16 fine-tuning on ggml-cuda with fusion into generated kernels (the default) learns as without it (SKEIN_FUSE=0): SmolLM2-135M, AdamW, 100 steps of 4 rows of 64 tokens of a fixed text in three orders (seeds); per window of 20 steps the fused runs\' mean loss lies in the band of the unfused runs (min..max, widened by a quarter of its width): the end-to-end criterion (round 2: in it at every window of 300 steps)', function () {
    $dir = getenv('SMOLLM2_DIR') ?: getenv('HOME') . '/models/smollm2-135m';
    $gpu = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda')));
    if (!$gpu || !is_dir($dir)) { echo "     (skipped: needs ggml-cuda and SmolLM2-135M)\n"; return; }
    $ids = Skein\tokenizers\load($dir)->encode(file_get_contents(dirname(__DIR__, 4) . '/skeinlang/LANGUAGE.md'));
    $rows = [];
    for ($i = 0; $i + 65 <= count($ids) && count($rows) < 32; $i += 65) $rows[] = array_slice($ids, $i, 65);
    $curve = function (string $fuse, int $seed) use ($dir, $rows, $gpu) {
        $was = getenv('SKEIN_FUSE'); $wasm = getenv('SKEIN_FUSE_MEASURE');
        putenv("SKEIN_FUSE=$fuse");
        // (compiler round 4) every group a kernel: the test is of the kernels' numerics. With the cost model choosing (some groups kernels,
        // some their operations: a third mix of roundings) seed 1 has an excursion at steps 63-64 (0.275 against 0.141 unfused, 0.171 with
        // every kernel) and its window leaves the band of three runs; over 8 seeds the three are the same (window 4: 0.1050 unfused,
        // 0.1062 every kernel, 0.1064 chosen), and with every kernel declined the losses are the unfused ones bit for bit
        putenv('SKEIN_FUSE_MEASURE=0');
        try {
            mt_srand($seed);
            $t = new Trainer(load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-4), precision: DType::BFloat16,
                devices: ["ggml:$gpu[0]"], checkpointLayers: false, project: new Skein\Project());
            $order = []; $loss = [];
            for ($s = 0; $s < 100; $s++) {
                if (count($order) < 4) { $p = range(0, count($rows) - 1); shuffle($p); $order = array_merge($order, $p); }
                $loss[] = $t->step(next_token_batch(array_map(fn($k) => $rows[$k], array_splice($order, 0, 4))))->value;
            }
            return array_map(fn($c) => array_sum($c) / count($c), array_chunk($loss, 20));
        } finally { putenv($was === false ? 'SKEIN_FUSE' : "SKEIN_FUSE=$was"); putenv($wasm === false ? 'SKEIN_FUSE_MEASURE' : "SKEIN_FUSE_MEASURE=$wasm"); }
    };
    $plain = $fused = [];
    foreach ([1, 2, 3] as $seed) { $plain[] = $curve('0', $seed); $fused[] = $curve('1', $seed); }
    $bad = [];
    foreach ($plain[0] as $w => $_) {
        $u = array_column($plain, $w); $f = array_sum(array_column($fused, $w)) / 3;
        $lo = min($u); $hi = max($u); $m = 0.25 * ($hi - $lo) + 1e-3;
        if ($f < $lo - $m || $f > $hi + $m) $bad[] = sprintf('steps %d-%d: fused %.4f, unfused %.4f..%.4f', 20 * $w + 1, 20 * $w + 20, $f, $lo, $hi);
    }
    check(!$bad && $fused[0][4] < 0.5 * $fused[0][0], implode('; ', $bad) . sprintf(' (fused first window %.3f, last %.3f)', $fused[0][0], $fused[0][4]));
});

t('Optimizer::destinations: the parameters\' destinations are made once for the same tensors, and again when a parameter\'s tensor is another one (the step writes into the new one)', function () {
    $data = Skein\data\two_moons(n: 64, noise: 0.1, seed: 1);
    $rng = new Skein\train\Rng(seed: 7);
    $l1 = new Skein\nn\Linear(2, 4, 'points', rng: $rng, name: 'l1');
    $m = new Skein\nn\Linear(4, 2, new Tanh($l1), rng: $rng, name: 'l2');
    $t = new Trainer($m, loss: fn($scores, $b) => new CrossEntropy($scores, $b['labels']), optimizer: new AdamW(lr: 0.05), backend: 'reference', project: P());
    for ($k = 0; $k < 3; $k++) $t->step($data)->value;
    $old = $t->parameters['l1.bias']->value;
    $before = $old->toArray();
    $new = Buffers\Buffer::fromString(pack('f*', ...$before))->view(DType::Float32, [4]);   /* (the same values in another tensor) */
    $p = $t->parameters['l1.bias']; $p->value = $new;
    $t->step($data)->value;
    check($old->toArray() === $before, 'the old tensor is not written any more');
    check($new->toArray() !== $before, 'the new tensor holds the step\'s update');
    $after = $new->toArray();
    $t->step($data)->value;
    check($new->toArray() !== $after && $old->toArray() === $before, 'and the next step too');
});

// (cleanup 4) placement() and save() describe the graph the last step ran, not the last one made: two batch shapes alternating left the plan of the
// other shape beside the inputs of this one
t('Trainer: placement() after steps of two batch shapes is the plan of the shape that ran last', function () {
    $make = function () {
        $rng = new Skein\train\Rng(seed: 7);
        $l1 = new Skein\nn\Linear(2, 16, 'points', rng: $rng, name: 'l1');
        return new Skein\nn\Linear(16, 2, new Tanh($l1), rng: $rng, name: 'l2');
    };
    $loss = fn($scores, $b) => new CrossEntropy($scores, $b['labels']);
    $big = Skein\data\two_moons(n: 64, noise: 0.1, seed: 1);
    $small = Skein\data\two_moons(n: 32, noise: 0.1, seed: 2);
    $a = new Trainer($make(), loss: $loss, optimizer: new AdamW(lr: 0.05), backend: 'reference', project: P());
    foreach ([$big, $small, $big] as $b) $a->step($b);
    $b = new Trainer($make(), loss: $loss, optimizer: new AdamW(lr: 0.05), backend: 'reference', project: P());
    $b->step($big);
    $shape = fn(array $p) => json_encode(array_map(fn($s) => [$s['target'], $s['state'], $s['activations']], $p['stages']));
    $pa = $a->placement(); $pb = $b->placement();
    check($shape($pa) === $shape($pb) && count($pa['stages']) === count($pb['stages']), "after big, small, big the plan is not the big one's:\n" . json_encode([$pa, $pb]));
});
