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
