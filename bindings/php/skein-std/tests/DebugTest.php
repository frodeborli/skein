<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\Input;
use Skein\train\{AdamW, Parameters};
use function Skein\models\load;
use Skein\{Cast, CrossEntropy, Slice};

t('debugging: the models label their places (layer.<l>.<what>, embed, norm, logits); the same training code runs eagerly with the same losses', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1))];
    $runs = [];
    foreach ([false, 'reference'] as $eager) {
        $P = new Parameters($dir);
        $m = load($dir, weights: $P);
        $loss = new CrossEntropy(new Slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
        $opt = new AdamW(1e-2);
        $opt->project = Skein\internal\reference();
        $g = $opt->graph($loss, $P->inputs);
        if (!$eager) {
            $labels = $g->labels();
            check(in_array('layer.1.attention', $labels, true) && in_array('layer.0.mlp', $labels, true) && in_array('logits', $labels, true), 'labels ' . json_encode($labels));
        }
        $vals = $P->values; $st = $opt->state($vals);
        Skein\eager($eager);
        try { $l = []; for ($s = 1; $s <= 2; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data)->value; } finally { Skein\eager(false); }
        $runs[] = $l;
    }
    check($runs[0] === $runs[1], 'eager ' . json_encode($runs[1]) . ' compiled ' . json_encode($runs[0]));
});

t('debugging: findNonFinite() names the first operation that makes a non-finite value from finite operands, in the model\'s terms (a layer whose norm overflows attention)', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $w = new Skein\safetensors\Weights($dir);
    $name = 'model.layers.1.input_layernorm.weight';
    $bad = Skein\internal\reference()->compute(new Skein\Graph([new Cast($w->get($name), DType::Float32) * 1e20]))[0];
    $m = new Skein\models\Llama($w->withTensors([$name => $bad]), Skein\models\internal\config($dir));
    $r = $m->forward(8)->findNonFinite(['tokens' => I([5, 17, 3, 42, 8, 99, 1, 23])]);
    check($r['found'] && ($r['name'] ?? '') === 'attention' && $r['module'] === 'layer.1.attention', json_encode([$r['found'], $r['name'] ?? null, $r['module'] ?? null]));
    check($r['operands'][0]['nonfinite'] === 0 && $r['operands'][0]['max'] > 1e18 && $r['value']['nonfinite'] > 0, 'operands ' . json_encode($r['operands'][0]));
});

t('debugging: Qwen3.5 labels its places too (attn or linear_attn by the layer\'s kind)', function () {
    $m = load(__DIR__ . '/data/qwen3_5-tiny');
    $labels = $m->forward(4)->labels();
    check(in_array('layer.0.attn_norm', $labels, true) && in_array('layer.0.mlp', $labels, true) && in_array('logits', $labels, true)
        && (in_array('layer.0.linear_attn', $labels, true) || in_array('layer.0.attn', $labels, true)), json_encode($labels));
});
