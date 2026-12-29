<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Parameter, Graph};
use Skein\nn\{Dropout, Conv2d, BatchNorm2d, ReLU, GELU, MaxPool2d, AvgPool2d, Flatten, Linear, Embedding, LSTM, GRU, LayerNorm, MultiheadAttention, GroupNorm};
use Skein\train\{AdamW, Rng, SGD, Trainer};
use function Skein\nn\{parameters, state_dict, load_state_dict};
use Skein\{Add, BroadcastTo, CrossEntropy, LogicalOr, Permute, Reshape, Sub};
use Skein\nn\functional\MseLoss;

/*
 * Layers (Expressions built with their own Parameters, docs/design/expressions.md): PyTorch's state_dict names (the property paths that hold
 * the layers, or name:), so its checkpoints load (tests/tools/modules_torch.py wrote two), the Input 'training' of dropout and batch norm, the
 * Parameters that are not trained (batch norm's running statistics) updated by the Trainer, and the rules of holes.
 */

/** torch's nn.Sequential CNN of modules_torch.py: its layers named by position ("0.weight", "1.running_mean") */
final class TorchCnn extends Expression
{
    /** @var list<Expression> */
    public array $layers = [];

    public function __construct(?Rng $rng = null, ?Expression $x = null)
    {
        $l = &$this->layers;
        $l[] = new Conv2d(3, 4, 3, $x ?? new Input('x', DType::Float32, [2, 3, 8, 8]), padding: 1, rng: $rng, name: '0');
        $l[] = new BatchNorm2d(4, $l[0], name: '1');
        $l[] = new ReLU($l[1]);
        $l[] = new MaxPool2d(2, $l[2]);
        $l[] = new Conv2d(4, 6, 3, $l[3], padding: 1, rng: $rng, name: '4');
        $l[] = new GELU($l[4]);
        $l[] = new AvgPool2d(2, $l[5]);
        $l[] = new Flatten($l[6]);
        $l[] = new Linear(6 * 2 * 2, 5, $l[7], rng: $rng, name: '8');
        parent::__construct($l[8]);
    }
}

/** modules_torch.py's SeqNet: tokens [2, 5]; its Parameters named by the properties that hold its layers (emb.weight, attn.out_proj.weight, ...) */
final class SeqNet extends Expression
{
    public readonly Embedding $emb;
    public readonly LSTM $lstm;
    public readonly GRU $gru;
    public readonly LayerNorm $ln;
    public readonly MultiheadAttention $attn;
    public readonly GroupNorm $gn;
    public readonly Linear $head;

    public function __construct(?Rng $rng = null)
    {
        $this->emb = new Embedding(10, 8, new Input('tokens', DType::Int64, [2, 5]), rng: $rng);
        $this->lstm = new LSTM(8, 8, new Permute($this->emb, [1, 0, 2]), rng: $rng);   // (sequence first)
        $this->gru = new GRU(8, 8, $this->lstm, rng: $rng);
        $this->ln = new LayerNorm(8, new Permute($this->gru, [1, 0, 2]));
        $this->attn = new MultiheadAttention(8, 2, $this->ln, rng: $rng);
        $y = $this->ln + $this->attn;
        $this->gn = new GroupNorm(2, 8, new Permute($y, [0, 2, 1]));
        $this->head = new Linear(8, 3, new Permute($this->gn, [0, 2, 1]), rng: $rng);
        parent::__construct($this->head);
    }
}

function flat_values(Tensor $t): array
{
    $f = [];
    $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
    array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; });
    return $f;
}

t('layers: PyTorch checkpoints load by their state_dict names (an nn.Sequential CNN with a trained batch norm; Embedding, LSTM, GRU, LayerNorm, MultiheadAttention, GroupNorm, Linear), and the models give PyTorch\'s outputs not training (within 1e-5)', function () {
    $ref = json_decode(file_get_contents(__DIR__ . '/data/torch-modules.json'), true);
    $cases = [
        'cnn' => [new TorchCnn(new Rng(seed: 1)), ['x' => Buffer::fromString(pack('g*', ...$ref['cnn']['x']))->view(DType::Float32, [2, 3, 8, 8])]],
        'seq' => [new SeqNet(new Rng(seed: 1)), ['tokens' => Buffer::fromString(pack('q*', ...$ref['seq']['tokens']))->view(DType::Int64, [2, 5])]],
    ];
    foreach ($cases as $name => [$net, $x]) {
        $file = __DIR__ . "/data/torch-$name.safetensors";
        $names = (new Skein\safetensors\Weights($file))->names();
        $have = array_keys(state_dict($net));
        sort($names); sort($have);
        check($have === $names, "$name: names " . json_encode($have) . ', torch\'s ' . json_encode($names));
        load_state_dict($net, $file);
        $y = flat_values(P()->compute($net, $x));   // (not training: the default)
        $d = 0.0;
        foreach ($ref[$name]['y'] as $i => $w) $d = max($d, abs($y[$i] - $w));
        check(count($y) === count($ref[$name]['y']) && $d < 1e-5, "$name: off by $d");
    }
    $net = new TorchCnn(new Rng(seed: 1));
    try { load_state_dict($net, ['0.weight' => state_dict($net)['0.weight']]); check(false, 'a partial load: no error'); }
    catch (ValueError $e) { check(str_starts_with($e->getMessage(), 'load(): no value for ') && str_contains($e->getMessage(), '0.bias') && !str_contains($e->getMessage(), '0.weight'), $e->getMessage()); }
    load_state_dict($net, ['0.weight' => state_dict($net)['0.weight']], strict: false);
});

t('masks follow PyTorch (true: not looked at): MultiheadAttention with torch\'s boolean attn_mask [T, S], key_padding_mask [B, S] and both gives torch\'s outputs (within 1e-5)', function () {
    $ref = json_decode(file_get_contents(__DIR__ . '/data/torch-modules.json'), true)['mha'];
    load_state_dict($seq = new SeqNet(), __DIR__ . '/data/torch-seq.safetensors');
    $trained = array_filter(state_dict($seq->attn), fn($k) => !str_starts_with($k, 'parameter.'), ARRAY_FILTER_USE_KEY);   // (the layer's own, by its properties: in_proj_weight, out_proj.weight, ...; the layers before it, which it reads, are parameter.<n>)
    $y = Buffer::fromString(pack('g*', ...$ref['y']))->view(DType::Float32, [2, 5, 8]);
    $attnMask = Buffer::fromString(pack('C*', ...$ref['attn_mask']))->view(DType::Bool, [5, 5]);
    $padding = Buffer::fromString(pack('C*', ...$ref['key_padding_mask']))->view(DType::Bool, [2, 5]);
    $pad = new BroadcastTo(new Reshape($padding, [2, 1, 1, 5]), [2, 1, 5, 5]);   // key_padding_mask as a mask of every query
    $cases = ['attn' => $attnMask, 'padding' => $pad, 'both' => new LogicalOr(new BroadcastTo($attnMask, [2, 1, 5, 5]), $pad)];
    foreach ($cases as $name => $masked) {
        load_state_dict($attn = new MultiheadAttention(8, 2, new Input('y', DType::Float32, [2, 5, 8]), masked: $masked), $trained);
        $got = flat_values(P()->compute($attn, ['y' => $y]));
        $d = 0.0;
        foreach ($ref[$name] as $i => $w) $d = max($d, abs($got[$i] - $w));
        check(count($got) === count($ref[$name]) && $d < 1e-5, "$name: off by $d");
    }
});

t('layers: the Input \'training\' is true in a Trainer\'s step, false unless given (round 59: its default); the Trainer updates batch norm\'s running statistics and its step count by themselves (their update)', function () {
    $net = new TorchCnn(new Rng(seed: 1));
    $x = Skein\nn\init\normal([2, 3, 8, 8], new Rng(seed: 9));
    $bn = $net->layers[1];
    $buffers = array_keys(parameters($net, false));
    sort($buffers);
    check(!$bn->running_mean->trainable && $bn->weight->trainable && $buffers === ['1.num_batches_tracked', '1.running_mean', '1.running_var'], json_encode($buffers));
    $eval = flat_values(P()->compute($net, ['x' => $x, 'training' => false]));
    $train = flat_values(P()->compute($net, ['x' => $x, 'training' => true]));
    check(flat_values(P()->compute($net, ['x' => $x])) === $eval, 'not given: false (not training)');
    check(isset((new Skein\Graph(['y' => $net]))->inputs['training']), 'training is still an Input of the graph, which can be given');
    check($eval !== $train, 'training: the batch\'s statistics');
    $before = $bn->running_mean->value->toArray();
    $labels = Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2]);
    $t = new Trainer($net, loss: fn($scores, $b) => new CrossEntropy($scores, $b['labels']), optimizer: new SGD(lr: 0.1), backend: 'reference', project: P());
    check(isset($t->buffers['1.running_mean']) && !isset($t->buffers['training']), 'its buffers: ' . json_encode(array_keys($t->buffers)));
    $t->step(['x' => $x, 'labels' => $labels]);
    $t->step(['x' => $x, 'labels' => $labels]);
    check($bn->running_mean->value->toArray() !== $before, 'the running mean moved');
    check($bn->num_batches_tracked->value->toArray() === 2, 'two steps tracked: ' . json_encode($bn->num_batches_tracked->value->toArray()));
});

t('layers: Trainer::resume() gives the Parameters of a model built again the saved numbers (trained and not), and goes on as if never stopped', function () {
    $x = Skein\nn\init\normal([2, 3, 8, 8], new Rng(seed: 9));
    $batch = ['x' => $x, 'labels' => Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2])];
    $loss = fn($scores, $b) => new CrossEntropy($scores, $b['labels']);
    $a = new TorchCnn(new Rng(seed: 1));
    $ta = new Trainer($a, loss: $loss, optimizer: new SGD(lr: 0.1), backend: 'reference', project: P());
    $ta->step($batch); $ta->step($batch);
    $dir = sys_get_temp_dir() . '/skein-modules-resume-' . getmypid();
    $ta->save($dir);
    $want = $ta->step($batch)->value;
    $b = new TorchCnn(new Rng(seed: 2));   // other starting weights: the checkpoint's must replace them
    $tb = Trainer::resume($dir, loss: $loss, model: $b, backend: 'reference', project: P());
    array_map('unlink', glob("$dir/*")); rmdir($dir);
    check($tb->model === $b && $tb->steps === 2, 'resumed at step 2 with the model given');
    check($b->layers[1]->num_batches_tracked->value->toArray() === 2, 'the step count of batch norm restored');
    $got = $tb->step($batch)->value;
    check($got === $want, "the third step's loss $got, without stopping $want");
    check($b->layers[1]->running_var->value->toArray() === $a->layers[1]->running_var->value->toArray(), 'the same running statistics');
});

t('layers without an Rng draw from the library\'s generator: Skein\\seed(n) before making them gives the same weights each time (and those of an Rng(seed: n)), another seed others; a Dropout without an Rng uses it too, its masks the same after the same seed', function () {
    $v = fn(Expression $l) => array_map(fn($t) => $t->toArray(), state_dict($l));
    Skein\seed(5); $a = $v(new TorchCnn());
    Skein\seed(5); $b = $v(new TorchCnn());
    $c = $v(new TorchCnn(new Rng(seed: 5)));
    Skein\seed(6); $d = $v(new TorchCnn());
    check($a === $b, 'the same seed: the same weights');
    check($a === $c, 'the generator seeded with 5 gives what Rng(seed: 5) gives');
    check($a['0.weight'] !== $d['0.weight'], 'another seed: other weights');
    check((new Dropout(0.5, new Input('x', DType::Float32, [3])))->rng === Rng::default(), 'a Dropout without an Rng: the library\'s generator');
    $x = Skein\nn\init\normal([2, 3, 8, 8], new Rng(seed: 9));
    $batch = ['x' => $x, 'labels' => Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2])];
    $loss = function () use ($batch) {
        Skein\seed(11);
        $net = new Dropout(0.5, new TorchCnn());
        return (new Trainer($net, loss: fn($s, $b) => new CrossEntropy($s, $b['labels']), optimizer: new SGD(lr: 0.1), backend: 'reference', project: P()))->step($batch)->value;
    };
    check($loss() === $loss(), 'the same seed: the same dropout masks, the same loss');
});

t('the glossary\'s rules (docs/glossary.md): a layer is an Expression with its own hole; built on another it has that one\'s holes; holes are objects (two of one name: an error that says to name them; one shared: none); withInputs() reuses the weights; a layer dropped after it is built on keeps its Parameters; getTensor()', function () {
    Skein\seed(3);
    $data = Skein\nn\init\normal([4, 8], new Rng(seed: 1));
    $h = new Linear(8, 16);
    check($h instanceof Expression && array_keys((new Graph([$h]))->inputs) === ['x'], 'a hole x (its type: the data\'s)');
    $h = new \Skein\Relu($h);                                    // (the first layer is dropped here)
    $y = new Linear(16, 4, $h);
    gc_collect_cycles();
    check(array_keys((new Graph([$y]))->inputs) === ['x'], 'one hole');
    $out = P()->compute($y, ['x' => $data]);
    check($out->shape->toArray() === [4, 4], 'computed');
    /* holes of one name */
    try { P()->compute(new Add(new Linear(8, 4), new Linear(8, 4)), ['x' => $data]); check(false, 'no error'); }
    catch (ValueError $e) { check(str_contains($e->getMessage(), "Two different inputs are named 'x': name them apart") && str_contains($e->getMessage(), "input: 'left'"), $e->getMessage()); }
    $two = new Add(new Linear(8, 4, 'left'), new Linear(8, 4, 'right'));
    check(array_keys((new Graph([$two]))->inputs) === ['left', 'right'], 'named apart');
    $x = new Input('x', DType::Float32, [null, 8]);
    $res = new Add(new Linear(8, 8, $x), $x);   // a residual: the same hole
    check(array_keys((new Graph([$res]))->inputs) === ['x'], 'shared');
    /* the same weights on another input */
    $l = new Linear(8, 4, 'a');
    $other = $l->withInputs(['a' => Skein\nn\init\normal([2, 8], new Rng(seed: 2))]);
    check(P()->compute($other)->toArray() === P()->compute($l, ['a' => Skein\nn\init\normal([2, 8], new Rng(seed: 2))])->toArray(), 'withInputs: the same numbers');
    $l->weight->value = Skein\nn\init\constant([4, 8], 0.0);
    check(max(array_map('abs', array_merge(...P()->compute(new Sub($other, $l->bias))->toArray()))) == 0.0, 'the same Parameter objects: their new numbers (W 0: the bias)');
    try { $l->getTensor(); check(false, 'no error'); } catch (ValueError $e) { check(str_contains($e->getMessage(), "open holes ('a')"), $e->getMessage()); }
    /* names: the property paths (round 58), name: overrides them; Parameters no property holds: parameter.<n> */
    check(array_keys(state_dict(new Linear(2, 3, name: 'fc1'))) === ['fc1.weight', 'fc1.bias'], 'name:');
    check(array_keys(state_dict(new Linear(2, 3))) === ['weight', 'bias'], 'the layer itself: its properties');
    check(array_keys(Skein\nn\parameters($two)) === ['parameter.0', 'parameter.1', 'parameter.2', 'parameter.3'], json_encode(array_keys(Skein\nn\parameters($two))));
    try { Skein\nn\parameters(new Add(new Linear(8, 4, 'p', name: 'fc'), new Linear(8, 4, 'q', name: 'fc'))); check(false, 'no error'); }
    catch (ValueError $e) { check(str_contains($e->getMessage(), "two Parameters are named 'fc.weight'"), $e->getMessage()); }
    /* the glossary's MLP trains */
    $train = new Trainer($y, loss: fn($out, $batch) => new MseLoss($out, $batch['y']), optimizer: new AdamW(lr: 0.01), backend: 'reference', project: P());
    $target = Skein\nn\init\normal([4, 4], new Rng(seed: 4));
    $first = $train->step(['x' => $data, 'y' => $target])->value;
    for ($k = 0; $k < 30; $k++) $last = $train->step(['x' => $data, 'y' => $target])->value;
    check($last < 0.5 * $first, "loss $first -> $last");
});

t('several results are one object: LSTM ->output (the object), ->hidden, ->cell; GRU ->output, ->hidden; BatchNorm2d ->output, ->mean, ->var; the last row of the outputs is the last hidden state', function () {
    $x = new Input('x', DType::Float32, [5, 2, 3]);
    $lstm = new LSTM(3, 4, $x, rng: new Rng(seed: 1));
    $gru = new GRU(4, 4, $lstm, rng: new Rng(seed: 2));
    check($lstm->output === $lstm && $gru->output === $gru, 'the object is the outputs');
    check($lstm->hidden->shape->toArray() === [2, 4] && $lstm->cell->shape->toArray() === [2, 4] && $gru->hidden->shape->toArray() === [2, 4], 'the last state [B, H]');
    check(!method_exists($lstm, 'outputs') && !method_exists($gru, 'outputs'), 'no outputs() beside the properties');
    $xv = Skein\nn\init\normal([5, 2, 3], new Rng(seed: 3));
    [$o, $h, $c, $go, $gh] = (new Skein\Graph(['o' => $lstm, 'h' => $lstm->hidden, 'c' => $lstm->cell, 'go' => $gru, 'gh' => $gru->hidden]))->compute(['x' => $xv]);
    check($o->toArray()[4] === $h->toArray() && $go->toArray()[4] === $gh->toArray(), 'the last step\'s output is the last hidden state');
    $f = new Skein\nn\functional\LstmCell(new Input('xc', DType::Float32, [2, 3]), new Input('h', DType::Float32, [2, 4]), new Input('c', DType::Float32, [2, 4]), ['weight_ih' => $lstm->weight_ih_l0, 'weight_hh' => $lstm->weight_hh_l0]);
    check($f->hidden === $f && $f->cell instanceof Expression, 'LstmCell: ->hidden (the object), ->cell');
    $bn = new BatchNorm2d(3, new Input('img', DType::Float32, [2, 3, 4, 4]));
    check($bn->output === $bn && $bn->mean === $bn->running_mean->update && $bn->var === $bn->running_var->update && !method_exists($bn, 'outputs'), 'BatchNorm2d: ->output (the object), ->mean and ->var (the new running statistics), no outputs()');
});

t('layers (round 66): Conv1d, ConvTranspose2d and RMSNorm: PyTorch\'s parameter names, shapes and starting bounds, and the functional operation over their weights (diffops checks those against torch)', function () {
    $x1 = new Input('x1', DType::Float32, [2, 3, 9]);
    $c1 = new Skein\nn\Conv1d(3, 4, 3, $x1, stride: 2, padding: 1, name: 'c1');
    $x2 = new Input('x2', DType::Float32, [1, 4, 5, 5]);
    $ct = new Skein\nn\ConvTranspose2d(4, 2, [3, 2], $x2, stride: 2, padding: 1, outputPadding: 1, name: 'ct');
    $rn = new Skein\nn\RMSNorm(6, new Input('x3', DType::Float32, [2, 6]), name: 'rn');
    $sd = state_dict(new Graph(['a' => $c1, 'b' => $ct, 'c' => $rn]));
    $shapes = array_map(fn($t) => $t->shape->toArray(), $sd);
    ksort($shapes);
    check($shapes === ['c1.bias' => [4], 'c1.weight' => [4, 3, 3], 'ct.bias' => [2], 'ct.weight' => [4, 2, 3, 2], 'rn.weight' => [6]], 'state_dict names and shapes as PyTorch\'s: ' . json_encode($shapes));
    $max = function (Tensor $t): float { $a = $t->toArray(); $m = 0.0; array_walk_recursive($a, function ($v) use (&$m) { $m = max($m, abs($v)); }); return $m; };
    check($max($sd['c1.weight']) <= 1 / sqrt(9) + 1e-6 && $max($sd['c1.bias']) <= 1 / sqrt(9) + 1e-6, 'Conv1d: weight and bias within 1/sqrt(in k)');
    check($max($sd['ct.weight']) <= 1 / sqrt(12) + 1e-6 && $max($sd['ct.bias']) <= 1 / sqrt(12) + 1e-6, 'ConvTranspose2d: within 1/sqrt(out kh kw) (PyTorch\'s fan_in of its weight)');
    check($rn->weight->value->toArray() === [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] && $rn->eps === null, 'RMSNorm: weight ones, eps null (the dtype\'s epsilon)');
    $v1 = Tensor::fromArray(array_map(fn($i) => sin($i), range(1, 54)), DType::Float32)->reshape([2, 3, 9]);
    $v2 = Tensor::fromArray(array_map(fn($i) => cos($i), range(1, 100)), DType::Float32)->reshape([1, 4, 5, 5]);
    close($c1->compute(['x1' => $v1])->toArray(), (new Skein\nn\functional\Conv1d($v1, $c1->weight, $c1->bias, 2, 1))->compute()->toArray(), 1e-6, 'Conv1d over its weights');
    $y = $ct->compute(['x2' => $v2]);
    check($y->shape->toArray() === [1, 2, 10, 9], 'ConvTranspose2d: (H - 1) s - 2 p + (k - 1) + op + 1: ' . json_encode($y->shape->toArray()));
    close($y->toArray(), (new Skein\nn\functional\ConvTranspose2d($v2, $ct->weight, $ct->bias, 2, 1, 1))->compute()->toArray(), 1e-6, 'ConvTranspose2d over its weights');
    $v3 = Tensor::fromArray([[1.0, -2.0, 3.0, 0.5, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]], DType::Float32);
    $ms = (1 + 4 + 9 + 0.25 + 0 + 1) / 6;
    close($rn->compute(['x3' => $v3])->toArray(), [[1 / sqrt($ms + 1.1920928955078125e-7), -2 / sqrt($ms + 1.1920928955078125e-7), 3 / sqrt($ms + 1.1920928955078125e-7), 0.5 / sqrt($ms + 1.1920928955078125e-7), 0.0, 1 / sqrt($ms + 1.1920928955078125e-7)], array_fill(0, 6, 2 / sqrt(4 + 1.1920928955078125e-7))], 1e-6, 'RMSNorm: x / sqrt(mean(x^2) + eps)');
});

t('AvgPool2d over the whole of an unpadded input (global average pooling, ResNet\'s last) is one sum over both axes, not kh kw one-element slices (widen round 14: 49 slices and adds for a 7 x 7, each slice\'s gradient a padding of the whole): each plane\'s mean, within Float32 rounding', function () {
    $x = new Input('x', DType::Float32, [2, 3, 7, 7]);
    $y = new AvgPool2d(7, $x);
    $v = []; mt_srand(3);
    for ($i = 0; $i < 2 * 3 * 49; $i++) $v[] = mt_rand() / mt_getrandmax() - 0.5;
    $g = new Skein\Graph(['y' => $y]);
    $got = flat(P()->compute($g, ['x' => F($v, [2, 3, 7, 7])])[0]);
    $ops = P()->stats($g)['plans'][0]['operations'] ?? 0;
    check($ops > 0 && $ops < 8, "$ops operations (the windows' slices: about 100)");
    check(count($got) === 6, 'shape: ' . count($got) . ' values');
    foreach ($got as $p => $g) {
        $m = array_sum(array_slice($v, 49 * $p, 49)) / 49;
        check(abs($g - $m) <= 1e-6, "plane $p: $g, the mean $m");
    }
});
