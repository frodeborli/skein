<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* scenario c: training. A small VAE (drawing its noise in the graph from a seeded Rng) and a small transformer (llama-tiny), each trained a few steps,
 * saved, resumed and trained more, on the scenario's device. Against PyTorch (the families' reference losses), against itself (the same seed gives
 * bit-identical losses; a run of steps, a save, a resume and the rest equals the run without the stop), and the weights and the optimizer's state of a
 * one-device Trainer stay on the device, before and after a resume (no weights move between steps: the step's plan copies its inputs only). */
require_once __DIR__ . '/lib.php';
$f = $GLOBALS['argv'][1] ?? ''; $GLOBALS['argv'][1] = "\0none";   // (FamiliesTest.php, TrainerTest.php: only their models and helpers are wanted, not their tests)
require_once SC_DIR . '/FamiliesTest.php';
require_once SC_DIR . '/TrainerTest.php';
$GLOBALS['argv'][1] = $f;
use Buffers\DType;
use Skein\train\{AdamW, Rng, SGD, Trainer};
use function Skein\models\load;
use function Skein\text\next_token_batch;

/** the step graph's plan copies: [inputs copied in the last step, results read] */
function sc_trainer_copies(Trainer $t): array
{
    $gs = (fn() => $this->graphs)->call($t);
    $g = end($gs);
    return sc_copies((fn() => $this->project)->call($t), $g);
}

function sc_trainer_on_device(Trainer $t, string $what): void
{
    if (!sc_on_card()) return;
    check(!sc_host_values($t->values()), "$what: parameters in host memory: " . json_encode(sc_host_values($t->values())));
    $state = (fn() => $this->state)->call($t);
    check(!sc_host_values($state), "$what: the optimizer's state in host memory: " . json_encode(sc_host_values($state)));
}

sc('c1-vae', function () {
    $dev = sc_device();
    $ref = fam_ref()['vae'];
    $batch = array_map('fam_tensor', $ref['batch']);
    $lr = fam_ref()['lr'];
    // against PyTorch: three SGD steps from its initial values
    [$model, $loss] = fam_model('vae');
    $t = new Trainer($model, loss: $loss, optimizer: new SGD(lr: $lr), backend: 'ggml', options: ['device' => $dev], project: P());
    $l = [];
    for ($s = 0; $s < fam_ref()['steps']; $s++) $l[] = $t->step($batch)->value;
    check(fam_diff($l, $ref['losses']) < 1e-3, 'the losses ' . json_encode($l) . ', torch ' . json_encode($ref['losses']));
    sc_phase('vae vs torch', 15);
    // the noise only (no update: the losses differ by the noise alone): the same seed twice gives the same losses, bit for bit, though the second step graph is made from
    // what the first one's compile kept (a fusion replay that formed other groups rounded differently: losses 2e-7 apart), and each step draws other noise
    $noise = [];
    for ($k = 0; $k < 2; $k++) {
        $rng = new Rng(seed: 11);
        [$model, $loss] = fam_model('vae', $rng->normal([8, 4]));
        $t = new Trainer($model, loss: $loss, optimizer: new SGD(lr: 0.0), backend: 'ggml', options: ['device' => $dev], project: P());
        $noise[$k] = [];
        for ($s = 0; $s < 3; $s++) $noise[$k][] = $t->step($batch)->value;
        check($rng->offset > 0, 'the Rng offset did not move');
    }
    check($noise[0] === $noise[1], 'the same seed, other losses: ' . json_encode($noise));
    check(count(array_unique(array_map('strval', $noise[0]))) === 3, 'a step drew the noise of another: ' . json_encode($noise[0]));
    sc_phase('vae noise only, twice', 28);
    // a seeded run: 6 AdamW steps, noise drawn in the graph; twice (bit-identical), and each step draws other noise
    $run = function (int $stop = 0, ?string $dir = null) use ($dev) {
        $rng = new Rng(seed: 11);
        [$model, $loss] = fam_model('vae', $rng->normal([8, 4]));
        $b = ['x' => fam_tensor(fam_ref()['vae']['batch']['x'])];
        $t = new Trainer($model, loss: $loss, optimizer: new AdamW(lr: 0.01), backend: 'ggml', options: ['device' => $dev], project: P());
        $l = [];
        for ($s = 0; $s < 6; $s++) {
            if ($s === $stop && $dir !== null) {   // save, and go on in a Trainer made from the checkpoint (a model built again, its Rng with the offset the checkpoint holds)
                $t->save($dir);
                $rng2 = new Rng(seed: 11);
                [$model2, $loss2] = fam_model('vae', $rng2->normal([8, 4]));
                $t = Trainer::resume($dir, $loss2, $model2, backend: 'ggml', options: ['device' => $dev], project: P());
                // (what resume() loaded is in host memory: libskein makes it resident once the steps show they cross the link every time; checked below)
                check($t->steps === $stop, "resumed at step {$t->steps}");
            }
            $l[] = $t->step($b)->value;
            if ($s === 4 && $dir === null) { sc_trainer_on_device($t, 'vae'); $GLOBALS['sc_vae_copies'] = sc_trainer_copies($t); }
            if ($s === 5 && $dir !== null) sc_trainer_on_device($t, 'vae after resume and three steps');
        }
        return $l;
    };
    $a = $run(); $b = $run();
    check($a === $b, 'the same seed, other losses: ' . json_encode([$a, $b]));
    check(count(array_unique(array_map('strval', $a))) === 6, 'a step drew the noise of another: ' . json_encode($a));
    [$in, $out] = $GLOBALS['sc_vae_copies'];
    check($in <= 4 && $out <= 4, "a steady VAE step copies $in inputs and reads $out results (the batch in, the loss out; no weights)");
    sc_phase('vae seeded twice', 28);
    $dir = sys_get_temp_dir() . '/sc-vae-' . getmypid(); @mkdir($dir);
    try { $c = $run(3, $dir); } finally { array_map('unlink', glob("$dir/*")); @rmdir($dir); }
    check($c === $a, 'the steps with a save and a resume in the middle differ from those without: ' . json_encode([$c, $a]));
    sc_phase('vae save + resume', 80);
    $ts = [];
    [$model, $loss] = fam_model('vae', (new Rng(seed: 3))->normal([8, 4]));
    $t = new Trainer($model, loss: $loss, optimizer: new AdamW(lr: 0.01), backend: 'ggml', options: ['device' => $dev], project: P());
    $b = ['x' => fam_tensor(fam_ref()['vae']['batch']['x'])];
    $t->step($b); $t->step($b);
    for ($i = 0; $i < 10; $i++) { $t0 = hrtime(true); $t->step($b)->value; $ts[] = (hrtime(true) - $t0) / 1e9; }
    return ['step' => sc_median($ts)];
});

sc('c2-transformer', function () {
    $dev = sc_device();
    $dir = SC_DIR . '/data/llama-tiny';
    $batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23]);
    $make = fn() => new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
        schedule: Skein\train\Schedule::warmupCosine(lr: 1e-2, warmup: 2, steps: 20), precision: DType::Float32, devices: ["ggml:$dev"], project: P());
    // the reference backend's run is the oracle
    $r = new Trainer(load($dir), loss: trainer_loss(), optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
        schedule: Skein\train\Schedule::warmupCosine(lr: 1e-2, warmup: 2, steps: 20), backend: 'reference', project: P());
    $want = [];
    for ($k = 0; $k < 10; $k++) $want[] = $r->step($batch)->value;
    unset($r);
    $t = $make();
    $l = [];
    for ($k = 0; $k < 10; $k++) {
        $l[] = $t->step($batch)->value;
        if ($k === 4) { sc_trainer_on_device($t, 'transformer'); $GLOBALS['sc_tr_copies'] = sc_trainer_copies($t); }
    }
    close($l, $want, 1e-3, 'the losses against the reference backend');
    check($l[9] < 0.5 * $l[0], 'the loss does not fall: ' . json_encode($l));
    [$in, $out] = $GLOBALS['sc_tr_copies'];
    check($in <= 4 && $out <= 4, "a steady transformer step copies $in inputs and reads $out results (no weights)");
    sc_phase('transformer 10 steps', 45);
    // the same seed (the model's initial values are the fixture's: the same run) gives bit-identical losses
    $t2 = $make();
    $l2 = [];
    for ($k = 0; $k < 10; $k++) $l2[] = $t2->step($batch)->value;
    check($l2 === $l, 'the same run twice, other losses: ' . json_encode([$l, $l2]));
    sc_phase('transformer again', 15);
    // 5 steps, save, resume, 5 steps: the steps without the stop, bit for bit
    $t3 = $make();
    $l3 = [];
    for ($k = 0; $k < 5; $k++) $l3[] = $t3->step($batch)->value;
    $tmp = sys_get_temp_dir() . '/sc-tr-' . getmypid();
    try {
        $t3->save($tmp);
        unset($t3);
        $t3 = Trainer::resume($tmp, trainer_loss(), schedule: Skein\train\Schedule::warmupCosine(lr: 1e-2, warmup: 2, steps: 20), devices: ["ggml:$dev"], project: P());
    } finally { array_map('unlink', glob("$tmp/*")); @rmdir($tmp); }
    check($t3->steps === 5, 'resumed at step ' . $t3->steps);
    $ts = [];
    for ($k = 5; $k < 10; $k++) {
        $t0 = hrtime(true); $l3[] = $t3->step($batch)->value;   /* (the steps after libskein has made what resume() loaded resident: the first ones cross it) */
        if ($k === 9) { [$in, $out] = sc_trainer_copies($t3); check($in <= 4 && $out <= 4, "a resumed step copies $in inputs and reads $out results (the weights resumed from host memory are moved with every step)"); }
    }
    check($l3 === $l, 'with a save and a resume in the middle, other losses: ' . json_encode([$l3, $l]));
    sc_phase('transformer save + resume', 70);
    /* the step's time is the steady one: libskein makes the weights resume() loaded resident after a few steps, and the plan's CUDA graphs are captured again for their new addresses (about 85 ms once, in the steps right after: the same cost whenever the promotion falls); the copies are asserted above, and the steps timed are the ones after it settled */
    for ($k = 10; $k < 16; $k++) { $t0 = hrtime(true); $t3->step($batch)->value; if ($k >= 13) $ts[] = (hrtime(true) - $t0) / 1e9; }
    return ['step' => sc_median($ts)];
});

/* scenario c3: the chess session's way of training (~/skein-chess/src/Model.php, model.php, small): causal transformer blocks over one token per board, the boards as
 * bytes unpacked to bits in the graph (a uint8 input), a policy head and a value head, a cross entropy with an ignored index and a second weighted, AdamW with weight decay
 * and clipNorm, a warmup + cosine schedule, on a placement (devices: [...], not options['device']: the plan goes through the placement's general path, where an optimizer's
 * decomposition leaves the step off the single-program run), the Parameters and the optimizer's state made in host memory. After a few steps they are the device's by libskein's
 * own measure, the steps cross the link with next to nothing of them and run as one program (cand4: 93 ms a step against 19; c2's llama-tiny is too small for the crossing to
 * matter), the step is timed against its baseline, and what the trained model says on a held-out batch is what the host reads off the same scores (an Argmax of 0 at every
 * position gave a top-1 of 0: the same session). */
sc('c3-placed-chess', function () {
    $dev = sc_device();
    [$n, $T, $d, $layers, $BYTES, $FEATURES, $MOVES] = [16, 32, 256, 4, 105, 840, 4168];
    $x = new Skein\Input('boards', DType::UInt8, [$n, $T, $BYTES]);
    $v = new Skein\Reshape(new Skein\Cast($x, DType::Float32), [$n, $T, $BYTES, 1]);
    $unit = fn(int $first) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => 2.0 ** -($i + $first), range(0, 7))))->view(DType::Float32, [8]);
    $bits = new Skein\Reshape(new Skein\Floor($v * $unit(0)) - 2.0 * new Skein\Floor($v * $unit(1)), [$n, $T, $FEATURES]);
    mt_srand(3);
    $pos = Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 0.02 * sqrt(-2 * log(mt_rand(1, 1 << 30) / (1 << 30))) * cos(2 * M_PI * mt_rand() / mt_getrandmax()), range(1, $T * $d))));
    $h = new Skein\nn\Linear($FEATURES, $d, $bits, name: 'board') + new Skein\Parameter($pos->view(DType::Float32, [1, $T, $d]), 'pos');
    for ($i = 0; $i < $layers; $i++) $h = new Skein\nn\TransformerBlock($d, intdiv($d, 64), $h, causal: true, activation: 'gelu', name: "blocks.$i");
    $h = new Skein\nn\LayerNorm($d, $h, name: 'ln');
    $graph = new Skein\Graph(['policy' => new Skein\nn\Linear($d, $MOVES, $h, name: 'policy'), 'value' => new Skein\nn\Linear($d, 3, $h, name: 'value')]);
    $batch = function (int $seed) use ($n, $T, $BYTES, $MOVES) {
        mt_srand($seed);
        $rows = [];
        for ($i = 0; $i < 64; $i++) { $b = array_fill(0, $BYTES, 0); for ($k = 0; $k < 32; $k++) $b[mt_rand(0, $BYTES - 1)] |= 1 << mt_rand(0, 7); $rows[] = pack('C*', ...$b); }
        $bytes = ''; for ($i = 0; $i < $n * $T; $i++) $bytes .= $rows[mt_rand(0, 63)];
        $ints = fn(array $v) => Buffers\Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [$n, $T]);
        return ['boards' => Buffers\Buffer::fromString($bytes)->view(DType::UInt8, [$n, $T, $BYTES]),
            'moves' => $ints(array_map(fn($i) => $i % 33 === 0 ? -100 : mt_rand(0, $MOVES - 1), range(1, $n * $T))), 'results' => $ints(array_map(fn() => mt_rand(0, 2), range(1, $n * $T)))];
    };
    $seed = 100;   // (a new batch of new host tensors every step, as training makes them: tensors reused by every step would hide what a step crosses)
    $t = new Trainer($graph, fn($o, $b) => new Skein\CrossEntropy($o['policy'], $b['moves'], ignoreIndex: -100) + 0.5 * new Skein\CrossEntropy($o['value'], $b['results']),
        new AdamW(6e-4, weightDecay: 0.05, clipNorm: 1.0), Skein\train\Schedule::warmupCosine(6e-4, 10, 1000, 3e-5), devices: ["ggml:$dev"], project: P());
    $weights = 4 * array_sum(array_map(fn($p) => array_product($p->value->shape->toArray()), $t->parameters));
    $link = function () use ($t) { $h = $t->placement()['handover']; return [$h['host_device_bytes_per_run'] * $h['runs'], $h['runs']]; };
    $l = [];
    for ($i = 0; $i < 8; $i++) $l[] = $t->step($batch($seed++))->value;
    [$b0, $r0] = $link();
    for ($i = 0; $i < 4; $i++) $l[] = $t->step($batch($seed++))->value;
    [$b1, $r1] = $link();
    $per = ($b1 - $b0) / max(1, $r1 - $r0);
    check($per < 0.03 * $weights, sprintf('bytes across the link per step after eight steps: %.0f of the Parameters\' %.0f (%.1f%%)', $per, $weights, 100 * $per / $weights));
    check(is_finite(end($l)), 'the loss: ' . json_encode($l));
    $ts = [];
    for ($i = 0; $i < 10; $i++) { $d = $batch($seed++); $t0 = hrtime(true); $t->step($d)->value; $ts[] = (hrtime(true) - $t0) / 1e9; }
    $whole = 0;
    $find = function ($a) use (&$find, &$whole) { foreach ($a as $k => $x2) { if ($k === 'whole_program_runs') $whole += $x2; elseif (is_array($x2)) $find($x2); } };
    $gs = (fn() => $this->graphs)->call($t);
    $find((fn() => $this->project)->call($t)->stats(end($gs)));
    check($whole >= 12, "runs of the step as one program of one stage: $whole of 22");
    // what the trained model says on a held-out batch: the device's Argmax against the host's own argmax of the same scores
    $held = ['boards' => $batch(2)['boards']];
    $scores = array_values($graph->compute($held))[0]->toArray();   // (the first output: the policy)
    $top = (new Skein\Argmax($graph->outputs['policy'], -1))->compute($held)->toArray();
    $same = $total = 0;
    foreach ($scores as $g => $row) foreach ($row as $p => $sc) { $total++; $same += array_search(max($sc), $sc) === $top[$g][$p]; }
    check($same === $total, "the device's argmax equals the host's on $same of $total positions of a held-out batch");
    sc_phase('placed chess', 120);
    return ['step' => sc_median($ts)];
});
