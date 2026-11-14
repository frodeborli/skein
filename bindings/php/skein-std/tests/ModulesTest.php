<?php
use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use Skein\nn\{Module, Sequential, Conv2d, BatchNorm2d, ReLU, GELU, MaxPool2d, AvgPool2d, Flatten, Linear, Embedding, LSTM, GRU, LayerNorm, MultiheadAttention, GroupNorm};
use Skein\train\{Rng, SGD, Trainer};
use function Skein\{permute_dims, cross_entropy};

/*
 * The layer objects (Skein\nn\Module): PyTorch's state_dict names, so its checkpoints load (tests/tools/modules_torch.py wrote two), train()/eval(),
 * and buffers the Trainer updates on its own.
 */

/** torch's nn.Sequential CNN of modules_torch.py */
function torch_cnn(Rng $rng): Sequential
{
    return new Sequential(new Conv2d(3, 4, 3, $rng, padding: 1), new BatchNorm2d(4), new ReLU(), new MaxPool2d(2), new Conv2d(4, 6, 3, $rng, padding: 1), new GELU(),
        new AvgPool2d(2), new Flatten(), new Linear(6 * 2 * 2, 5, $rng));
}

/** modules_torch.py's SeqNet */
final class SeqNet extends Module
{
    public Embedding $emb;
    public LSTM $lstm;
    public GRU $gru;
    public LayerNorm $ln;
    public MultiheadAttention $attn;
    public GroupNorm $gn;
    public Linear $head;

    public function __construct(Rng $rng)
    {
        $this->emb = new Embedding(10, 8, $rng);
        $this->lstm = new LSTM(8, 8, $rng);
        $this->gru = new GRU(8, 8, $rng);
        $this->ln = new LayerNorm(8);
        $this->attn = new MultiheadAttention(8, 2, $rng);
        $this->gn = new GroupNorm(2, 8);
        $this->head = new Linear(8, 3, $rng);
    }

    public function __invoke(Tensor|Expression $tokens): Expression
    {
        [$y] = $this->lstm(permute_dims($this->emb($tokens), [1, 0, 2]));   // (sequence first)
        [$y] = $this->gru($y);
        $y = $this->ln(permute_dims($y, [1, 0, 2]));
        $y = $y + $this->attn($y);
        $y = permute_dims($this->gn(permute_dims($y, [0, 2, 1])), [0, 2, 1]);
        return $this->head($y);
    }
}

function flat_values(Tensor $t): array
{
    $f = [];
    $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
    array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; });
    return $f;
}

t('layer objects: PyTorch checkpoints load by their state_dict names (an nn.Sequential CNN with a trained batch norm; Embedding, LSTM, GRU, LayerNorm, MultiheadAttention, GroupNorm, Linear), and the models give PyTorch\'s outputs not training (within 1e-5)', function () {
    $ref = json_decode(file_get_contents(__DIR__ . '/data/torch-modules.json'), true);
    $cases = [
        'cnn' => [torch_cnn(new Rng(seed: 1)), Buffer::fromString(pack('g*', ...$ref['cnn']['x']))->view(DType::Float32, [2, 3, 8, 8])],
        'seq' => [new SeqNet(new Rng(seed: 1)), Buffer::fromString(pack('q*', ...$ref['seq']['tokens']))->view(DType::Int64, [2, 5])],
    ];
    foreach ($cases as $name => [$net, $x]) {
        $file = __DIR__ . "/data/torch-$name.safetensors";
        $names = (new Skein\safetensors\Weights($file))->names();
        $have = array_keys($net->stateDict());
        sort($names); sort($have);
        check($have === $names, "$name: names " . json_encode($have) . ', torch\'s ' . json_encode($names));
        $net->load($file)->eval();
        $y = flat_values($net($x)->compute());
        $d = 0.0;
        foreach ($ref[$name]['y'] as $i => $w) $d = max($d, abs($y[$i] - $w));
        check(count($y) === count($ref[$name]['y']) && $d < 1e-5, "$name: off by $d");
    }
    $net = torch_cnn(new Rng(seed: 1));
    try { $net->load(['0.weight' => $net->stateDict()['0.weight']]); check(false, 'a partial load: no error'); }
    catch (ValueError $e) { check(str_contains($e->getMessage(), 'no value for 0.bias'), $e->getMessage()); }
    $net->load(['0.weight' => $net->stateDict()['0.weight']], strict: false);
});

t('layer objects: train() and eval() reach every layer; the Trainer updates batch norm\'s running statistics and its step count by itself, and puts the layers\' modes back', function () {
    $net = torch_cnn(new Rng(seed: 1));
    check($net->training && $net->layers[1]->training, 'training at first');
    $net->eval();
    check(!$net->layers[1]->training, 'eval() reaches the children');
    $net->train();
    $x = Skein\nn\init\normal([4, 3, 8, 8], new Rng(seed: 9));
    $labels = Buffer::fromString(pack('q*', 0, 1, 2, 3))->view(DType::Int64, [4]);
    $bn = $net->layers[1];
    $before = $bn->running_mean->toArray();
    $t = new Trainer($net, loss: fn($b) => cross_entropy($net($b['x']), $b['labels']), optimizer: new SGD(lr: 0.1), backend: 'reference');
    $net->eval();   // (the step trains whatever the mode)
    $t->step(['x' => $x, 'labels' => $labels]);
    $t->step(['x' => $x, 'labels' => $labels]);
    check($bn->running_mean->toArray() !== $before, 'the running mean moved');
    check($bn->num_batches_tracked->toArray() === 2, 'two steps tracked: ' . json_encode($bn->num_batches_tracked->toArray()));
    check(!$net->training && !$bn->training, 'the mode the layers had');
});

t('layer objects: Trainer::resume() of a Module gives the layers the saved weights and buffers, and goes on as if never stopped', function () {
    $x = Skein\nn\init\normal([4, 3, 8, 8], new Rng(seed: 9));
    $batch = ['x' => $x, 'labels' => Buffer::fromString(pack('q*', 0, 1, 2, 3))->view(DType::Int64, [4])];
    $train = function (Sequential $net) { return fn($b) => cross_entropy($net($b['x']), $b['labels']); };
    $a = torch_cnn(new Rng(seed: 1));
    $ta = new Trainer($a, loss: $train($a), optimizer: new SGD(lr: 0.1), backend: 'reference');
    $ta->step($batch); $ta->step($batch);
    $dir = sys_get_temp_dir() . '/skein-modules-resume-' . getmypid();
    $ta->save($dir);
    $want = $ta->step($batch);
    $b = torch_cnn(new Rng(seed: 2));   // other starting weights: the checkpoint's must replace them
    $tb = Trainer::resume($dir, loss: $train($b), model: $b, backend: 'reference');
    array_map('unlink', glob("$dir/*")); rmdir($dir);
    check($tb->module === $b && $tb->steps === 2, 'resumed at step 2 with the layers given');
    check($b->layers[1]->num_batches_tracked->toArray() === 2, 'the step count of batch norm restored');
    $got = $tb->step($batch);
    check($got === $want, "the third step's loss $got, without stopping $want");
    check($b->layers[1]->running_var->toArray() === $a->layers[1]->running_var->toArray(), 'the same running statistics');
});
