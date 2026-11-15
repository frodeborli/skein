<?php
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Parameter, Callback, Clamp, Mul, Graph};
use Skein\nn\{Linear, Conv2d, BatchNorm2d};
use Skein\train\{Rng, SGD, Trainer};
use function Skein\relu;
use function Skein\nn\{mse_loss, parameters, state_dict, load_state_dict};

/*
 * Round 58 (docs/design/expressions.md): Expression::compute() coalescing across fibers, callbacks on every backend, holes without a declared
 * type placed on devices, property-path names, the Trainer's warning about Parameters that only reach the output through a callback.
 */

function r58_f32(array $v, array $shape): Tensor { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
function r58_host(Tensor $t): array { return ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray(); }

/** the targets of a callback: the reference, each kind of ggml device, pjrt (as placement targets of one device) */
function r58_targets(): array
{
    $t = ['reference' => 'reference:cpu'];
    foreach (Skein\backends()['ggml'] ?? [] as $d) { $k = explode(':', $d)[0]; if ($k !== 'ggml-rpc' && !isset($t[$k])) $t[$k] = "ggml:$d"; }
    foreach (Skein\backends()['pjrt'] ?? [] as $d) { $t['pjrt'] ??= "pjrt:$d"; }
    return $t;
}

final class R58Mlp extends Expression
{
    public readonly Linear $fc1, $fc2;
    public function __construct(Expression $x)
    {
        $this->fc1 = new Linear(8, 16, $x, rng: new Rng(seed: 3));
        $this->fc2 = new Linear(16, 4, relu($this->fc1), rng: new Rng(seed: 4));
        parent::__construct($this->fc2);
    }
}

t('round 58: Expression::compute() from fibers coalesces as Graph::compute() does (one graph per recipe: one plan, one queue): fibers computing one model, and models built alike on the same Parameters, run in fewer runs than calls, and each gets its own rows, equal to its solo result', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $dev = Skein\backends()['ggml'][0];
    $prev = Skein\Context::default();
    Skein\Context::setDefault((new Skein\Context(priority: 'accurate'))->withDeterministic(false)->withBackend('ggml', ['device' => $dev, 'async_min_ns' => 0])->withBatching('dynamic', 16));   // (async_min_ns 0: every run asynchronous, however small)
    try {
        $x = new Input('x', DType::Float32, ['batch', 8]);
        $model = new R58Mlp($x);
        $rows = fn(int $k) => r58_f32(array_map(fn($i) => sin($k * 8 + $i), range(0, 15)), [2, 8]);
        $solo = [];
        for ($k = 0; $k < 6; $k++) $solo[$k] = r58_host($model->compute(['x' => $rows($k)]));
        $before = $model->stats()['batching'] ?? null;
        check($before !== null && $before['enabled'], 'batching enabled: ' . json_encode($before));
        /* six fibers on the one model; then six on models built alike (the same layers' Parameters, a new Expression each) */
        $alike = fn() => Skein\add($model->fc2, 0.0);
        foreach (['one model' => fn() => $model, 'built alike' => $alike] as $what => $make) {
            $b0 = $make()->stats()['batching'];
            $fns = [];
            for ($k = 0; $k < 6; $k++) $fns[$k] = function () use ($k, $make, $rows) { return r58_host($make()->compute(['x' => $rows($k)])); };
            [$res] = run_fibers($fns);
            $b1 = $make()->stats()['batching'];
            $runs = $b1['coalesced_runs'] - $b0['coalesced_runs'];   // (runs of several calls, and those calls; a call that ran alone counts in neither)
            $calls = $b1['coalesced_calls'] - $b0['coalesced_calls'];
            $total = $runs + 6 - $calls;
            check($runs >= 1 && $total < 6, "$what: 6 calls in $total runs ($calls of them coalesced into $runs)");
            echo "     ($what: 6 calls in $total runs)\n";
            foreach ($res as $k => $r) {
                $d = 0.0;
                foreach (array_merge(...$r) as $i => $v) $d = max($d, abs($v - array_merge(...$solo[$k])[$i]));
                check($d < 1e-5, "$what: fiber $k's rows differ from its solo result by $d");
            }
        }
        check($model->stats()['plans'] !== [] && count($model->stats()['plans']) <= 2, 'one plan for the recipe (plus the specialised one of its shape)');
    } finally {
        Skein\Context::setDefault($prev);
    }
});

t('round 58: a Callback runs between the compiled parts on every backend (the reference, each ggml device, pjrt): a chain of a fixed stage, a callback and a fixed Clamp stage gives the same numbers everywhere; a data source (a Closure without parameters) too', function () {
    $w = new Parameter(r58_f32([2.0, -1.0], [2]));
    $calls = 0;
    $e = Expression::of(new Input('x', DType::Float32, [null, 2]), new Mul(null, $w), function (Tensor $t) use (&$calls): Tensor {
        $calls++;
        return r58_f32(array_map(fn($v) => $v * 10, array_merge(...$t->toArray())), $t->shape->toArray());
    }, new Clamp(null, -15.0, 15.0));
    $src = Expression::of(fn(): Tensor => r58_f32([1, 2, 3], [3]), new Mul(null, 2.0));
    $x = r58_f32([1, 2, 3, 4], [2, 2]);
    foreach (r58_targets() as $label => $target) {
        $g = (new Graph(['y' => $e, 's' => $src]))->withBackend('auto', ['devices' => [$target]]);
        [$y, $s] = $g->compute(['x' => $x], 'y', 's');
        check(r58_host($y) === [[15.0, -15.0], [15.0, -15.0]] || r58_host($y) === [[15, -15], [15, -15]], "$label: " . json_encode(r58_host($y)));
        check(r58_host($s) == [2, 4, 6], "$label: the data source " . json_encode(r58_host($s)));
    }
    check($calls === count(r58_targets()), "the callback ran once per compute ($calls)");
});

t('round 58: holes without a declared type run on the devices (regression: a program with an untyped input was planned untyped, no ggml device claimed its operations, and the placement failed or fell back to the reference)', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $l = new Linear(2, 3, rng: new Rng(seed: 1));   // a hole 'x' of no declared type
    $want = r58_host((new Graph(['y' => $l]))->withBackend('reference')->compute(['x' => r58_f32([1, 2], [1, 2])])[0]);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        [$y] = (new Graph(['y' => $l]))->withBackend('auto', ['devices' => ["ggml:$d"]])->compute(['x' => r58_f32([1, 2], [1, 2])]);
        $got = r58_host($y);
        check(abs($got[0][0] - $want[0][0]) < 1e-5 && abs($got[0][2] - $want[0][2]) < 1e-5, "$d: " . json_encode($got) . ' vs ' . json_encode($want));
    }
});

t('round 58: Parameter names come from the property paths (nested layers and arrays of them: blocks.0.fc.weight), name: overrides them, and a state_dict round trip loads them back into a model built again', function () {
    $block = fn(Expression $x, int $s) => new class($x, $s) extends Expression {
        public readonly Linear $fc;
        public function __construct(Expression $x, int $s) { $this->fc = new Linear(4, 4, $x, rng: new Rng(seed: $s)); parent::__construct(relu($this->fc)); }
    };
    $make = function (int $seed) use ($block) {
        return new class(new Input('x', DType::Float32, [null, 4]), $block, $seed) extends Expression {
            public readonly array $blocks;
            public readonly Linear $head;
            public function __construct(Expression $x, Closure $block, int $seed)
            {
                $b = [];
                $h = $x;
                for ($i = 0; $i < 2; $i++) $h = $b[] = $block($h, $seed + $i);
                $this->blocks = $b;
                $this->head = new Linear(4, 1, $h, rng: new Rng(seed: $seed + 9), name: 'out');
                parent::__construct($this->head);
            }
        };
    };
    $a = $make(1);
    check(array_keys(state_dict($a)) === ['blocks.0.fc.weight', 'blocks.0.fc.bias', 'blocks.1.fc.weight', 'blocks.1.fc.bias', 'out.weight', 'out.bias'], json_encode(array_keys(state_dict($a))));
    $b = $make(50);
    $x = r58_f32(range(1, 8), [2, 4]);
    check(r58_host($a->compute(['x' => $x])) !== r58_host($b->compute(['x' => $x])), 'other seeds: other outputs');
    $file = sys_get_temp_dir() . '/r58-state-' . getmypid() . '.safetensors';
    Skein\safetensors\save(state_dict($a), $file);
    load_state_dict($b, $file);
    unlink($file);
    check(r58_host($a->compute(['x' => $x])) === r58_host($b->compute(['x' => $x])), 'loaded: the same outputs');
});

t('round 58: a Trainer warns when a Parameter reaches the output only through a callback (gradients stop there: it would never learn), and trains a chain with a callback at its end', function () {
    $w = new Parameter(r58_f32([1.0, 1.0], [2]));
    $l = new Linear(2, 2, rng: new Rng(seed: 1));
    $msgs = [];
    set_error_handler(function ($no, $msg) use (&$msgs) { $msgs[] = $msg; return true; });
    /* the Linear before the callback is behind it: a warning that names its Parameters; $w after it is not */
    $t = new Trainer(Expression::of($l, fn(Tensor $t) => $t, new Mul(null, $w)), loss: fn($o, $b) => mse_loss($o, $b['y']), optimizer: new SGD(lr: 0.1), backend: 'reference');
    restore_error_handler();
    check(count($msgs) === 1 && str_contains($msgs[0], 'only through a callback') && substr_count($msgs[0], 'parameter.') === 2, json_encode($msgs));
    $batch = ['x' => r58_f32([1, 2, 3, 4], [2, 2]), 'y' => r58_f32([0, 0, 0, 0], [2, 2])];
    $first = $t->step($batch);
    for ($k = 0; $k < 20; $k++) $last = $t->step($batch);
    check($last < $first, "the stage after the callback trains: $first -> $last");
});
