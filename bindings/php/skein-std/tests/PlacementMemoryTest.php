<?php
use Buffers\DType;
use Skein\Input;
use Skein\train\{AdamW, Model, Rng, Trainer};
use function Skein\cross_entropy;
use function Skein\models\load;
use function Skein\text\next_token_batch;

/**
 * per device of a plan that ran: [the plan's estimate (weights + state + activations of its stages), what the compiled stages hold there: each
 * stage's own memory and the inputs and results it is given (its state), and once the largest of the memory the stages share (ggml: the graph's
 * values, one buffer per device)]
 */
function estimate_and_measured(array $p): array
{
    $d = [];
    foreach ($p['stages'] as $k => $s) {
        $r = $p['ran'][$k] ?? null;
        if ($r === null || $s['host_in_place']) continue;
        $x = &$d[$s['target']];
        $x['est'] = ($x['est'] ?? 0) + $s['weights'] + $s['state'] + $s['activations'];
        $x['held'] = ($x['held'] ?? 0) + $r['backend_bytes'] - $r['backend_shared_bytes'] + $s['state'];
        $x['shared'] = max($x['shared'] ?? 0, $r['backend_shared_bytes']);
        unset($x);
    }
    return $d;
}

t('placement memory: the estimate is an upper bound of what the compiled stages hold, per device (training steps and forward passes of llama-tiny and qwen3_5-tiny, a classifier); no device needed more than estimated', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    $gpu = array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')));
    if (!in_array('ggml-cpu:0', $ggml, true) || !$gpu) { echo "     (skipped: it needs a GPU and the CPU of the ggml plugin)\n"; return; }
    $devs = ["ggml:$gpu[0]", 'ggml:ggml-cpu:0'];
    $plans = [];
    foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
        $dir = __DIR__ . "/data/$name";
        foreach ([8, 32] as $n) {
            $row = []; for ($i = 0; $i <= $n; $i++) $row[] = ($i * 7 + 3) % 100;
            $t = new Trainer(load($dir), loss: fn($o, $b) => cross_entropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: $devs);
            $t->step(next_token_batch($row));
            $plans["$name training, $n tokens"] = $t->placement();
            $g = load($dir)->forward($n)->withBackend('auto', ['devices' => $devs]);
            $in = ['tokens' => next_token_batch($row)['tokens']];
            $g->compute($in);
            $plans["$name forward, $n tokens"] = $g->placement($in);
        }
    }
    $rng = new Rng(seed: 3);
    $v = [];
    foreach (['l1' => [2, 64], 'l2' => [64, 2]] as $k => [$i, $o]) [$v["$k.weight"], $v["$k.bias"]] = Skein\nn\init\linear($i, $o, $rng);
    $t = new Trainer(new Model($v, fn($p, $b) => ['scores' => Skein\nn\linear(Skein\tanh(Skein\nn\linear($b['points'], $p['l1.weight'], $p['l1.bias'])), $p['l2.weight'], $p['l2.bias'])]),
        loss: fn($o, $b) => cross_entropy($o['scores'], $b['labels']), devices: $devs);
    $t->step(Skein\data\two_moons(512));
    $plans['a classifier, training'] = $t->placement();
    foreach ($plans as $what => $p) {
        foreach ($p['beyond_estimate'] as $dev => $b) check($b === 0, "$what: $dev needed $b bytes more than estimated");
        foreach (estimate_and_measured($p) as $dev => $x) check($x['held'] + $x['shared'] <= $x['est'], sprintf('%s on %s: %d bytes measured, %d estimated', $what, $dev, $x['held'] + $x['shared'], $x['est']));
    }
});

t('activation checkpointing saves memory on ggml (round 43): a 12-layer llama at 256 tokens, its training step with checkpointLayers on and off: the measured values of the step (ggml\'s layout of them) and the estimate both fall by more than a third with it, the estimate stays an upper bound; the losses agree; the automatic choice takes it where the step fits only with it, and says what it costs', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml plugin)\n"; return; }
    $dir = sys_get_temp_dir() . '/skein-deep-llama-' . getmypid();
    @mkdir($dir);
    $src = __DIR__ . '/data/llama-tiny';
    $c = json_decode(file_get_contents("$src/config.json"), true);
    $c['num_hidden_layers'] = 12;
    file_put_contents("$dir/config.json", json_encode($c));
    $w = Skein\safetensors\load("$src/model.safetensors")->outputs;
    $out = [];
    foreach ($w as $name => $v) {
        if (!preg_match('/^model\.layers\.(\d+)\.(.*)$/', $name, $m)) { $out[$name] = $v; continue; }
        for ($l = (int)$m[1]; $l < 12; $l += 2) $out["model.layers.$l.$m[2]"] = $v;   // (the two layers, repeated)
    }
    Skein\safetensors\save($out, "$dir/model.safetensors");
    $row = []; for ($i = 0; $i <= 256; $i++) $row[] = ($i * 7 + 3) % 100;
    $r = [];
    try {
        foreach ([false, true] as $ck) {
            $t = new Trainer(load($dir), loss: fn($o, $b) => cross_entropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: ['ggml:ggml-cpu:0' => '16G'], checkpointLayers: $ck);   // (a map: a placement, which gives the estimate)
            $loss = $t->step(next_token_batch($row));
            $p = $t->placement();
            foreach ($p['beyond_estimate'] as $dev => $b) check($b === 0, sprintf('checkpointing %s: %s needed %d bytes more than estimated', $ck ? 'on' : 'off', $dev, $b));
            $r[] = ['loss' => $loss, 'measured' => $p['ran'][0]['backend_shared_bytes'], 'estimated' => $p['stages'][0]['activations']];
        }
        /* automatic: a cap between the two needs, and checkpointing is chosen, with what it costs */
        $t = new Trainer(load($dir), loss: fn($o, $b) => cross_entropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-3), devices: ['ggml:ggml-cpu:0' => '26M']);
        $t->step(next_token_batch($row));
        $why = implode("\n", $t->placement()['explain']);
        check($t->model->checkpointLayers, "automatic: $why");
        check(preg_match('/without it the step does not fit the devices\. It computes the 12 layers again in the backward pass: about \d+% more compute per step, and saves about [\d.]+ GB/', $why) === 1, $why);
    } finally {
        array_map('unlink', glob("$dir/*"));
        rmdir($dir);
    }
    [$off, $on] = $r;
    check(abs($off['loss'] - $on['loss']) < 1e-4, "losses $off[loss] and $on[loss]");
    foreach (['measured', 'estimated'] as $k) check($on[$k] < $off[$k] * 2 / 3, sprintf('%s: %.1f MB with checkpointing, %.1f MB without', $k, $on[$k] / 2**20, $off[$k] / 2**20));
});
