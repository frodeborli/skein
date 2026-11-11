<?php
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\train\{AdamW, Parameters};
use function Skein\{cross_entropy, grad, softmax};
use function Skein\models\load;

t('cross_entropy: -log_softmax at the targets, mean / sum / none; its gradient is (softmax - one-hot) / N; stable for large logits', function () {
    $x = F([1, 2, 3, 0, 0, 1000], [2, 3]);
    $t = I([2, 0]);
    $ls = [log(exp(3) / (exp(1) + exp(2) + exp(3))), -1000 - log(2 + exp(-1000))];
    close(flat(cross_entropy($x, $t, 'none')), [-$ls[0], 1000.0], 1e-5);
    close(flat(cross_entropy($x, $t, 'sum')), [-$ls[0] + 1000.0], 1e-5);
    $in = new Input('x', DType::Float32, [2, 3]);
    $g = flat(grad(cross_entropy($in, $t), [$in])[0]->compute(['x' => $x]));
    $sm = flat(softmax($x));
    close($g, [$sm[0] / 2, $sm[1] / 2, ($sm[2] - 1) / 2, ($sm[3] - 1) / 2, $sm[4] / 2, $sm[5] / 2], 1e-6);
});

t('models: forward() gives the logits of every token; its last row is the step graph\'s (llama-tiny, transformers\' logits)', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $exp = json_decode(file_get_contents("$dir/expected.json"), true);
    $m = load($dir);
    $n = count($exp['tokens']);
    $l = $m->forward($n)->compute(['tokens' => I($exp['tokens']), 'position' => I([0])] + $m->newState($n), 'logits')[0];
    check($l->shape->toArray() === [$n, 128], 'shape ' . json_encode($l->shape->toArray()));
    close(array_slice(flat($l), ($n - 1) * 128), $exp['last_logits'], 2e-4, 'last logits');
    close(array_slice(flat($l), 0, 128), $exp['first_logits'], 2e-4, 'first logits');
});

t('train: Parameters + AdamW on llama-tiny, 10 steps: the loss falls; the moments and parameters are bound back', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $P = new Parameters($dir);
    $m = load($dir, weights: $P);
    $tok = [5, 17, 3, 42, 8, 99, 1, 23];
    $loss = cross_entropy(Skein\slice($m->forward(8)->outputs['logits'], [[0, 7]]), new Input('targets', DType::Int64, [7]));
    $opt = new AdamW(1e-2);
    $g = $opt->graph($loss, $P->inputs);
    check(count($P->inputs) === 20, count($P->inputs) . ' parameters');
    $vals = $P->values; $st = $opt->state($vals);
    $data = ['tokens' => I($tok), 'targets' => I(array_slice($tok, 1)), 'position' => I([0])] + $m->newState(8);
    $l = [];
    for ($s = 1; $s <= 10; $s++) $l[] = $opt->step($g, $vals, $st, $s, $data);
    check($l[9] < 0.5 * $l[0], 'loss ' . json_encode($l));
    check($vals['model.norm.weight'] !== $P->values['model.norm.weight'], 'parameters bound back');
});
