<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Gradients by Skein\grad() for grad_torch.py to compare with PyTorch's: writes <out>/ops.safetensors (per case its inputs, the random weights of
 * its loss sum(output * R) and the gradients, Float64 on the reference backend) and <out>/<model>.<backend>.safetensors (the cross-entropy of a tiny
 * model on a fixed sequence and its gradient for every parameter, Float32; also the loss of 50 AdamW steps when $train).
 * Run: php -d extension=... grad_dump.php <out dir> [reference|ggml-cuda:0|ggml-vulkan:0 ...] [--train]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use Skein\train\{AdamW, Parameters};
use Skein\{Arange, Attention, AttentionKv, Cast, CausalConv1d, Contiguous, CrossEntropy, Exp, GatedDeltaRule, Gelu, LayerNorm, Less, MatMul, Mul, Neg, Reshape, RmsNorm, Rope, Sigmoid, Silu, Slice, Softmax, Softplus, Sum};

$out = $argv[1] ?? die("usage: grad_dump.php <out dir> [backend ...] [--train]\n");
$backends = array_values(array_filter(array_slice($argv, 2), fn($a) => $a[0] !== '-')) ?: ['reference'];
$train = in_array('--train', $argv, true);
@mkdir($out, 0777, true);

function project_for(string $backend): Skein\Project
{
    if ($backend === 'reference') return Skein\internal\reference();
    if (str_starts_with($backend, 'pjrt-')) {   /* pjrt-cuda:0, or pjrt-cuda:0@high: the precision of the products */
        [$d, $prec] = explode('@', $backend . '@highest');
        return new Skein\Project(backend: 'pjrt', options: ['device' => $d, 'matmul_precision' => $prec]);
    }
    return new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
}

/** safetensors from name => Tensor (contiguous host copies) and string metadata */
function write_safetensors(string $file, array $tensors, array $meta = []): void
{
    $h = []; $data = ''; $codes = ['Float64' => 'F64', 'Float32' => 'F32', 'Int64' => 'I64', 'Int32' => 'I32'];
    foreach ($tensors as $name => $t) {
        $t = $t instanceof Expression ? Skein\Project::default()->compute($t) : $t;
        $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
        $b = Skein\Project::default()->compute(new Contiguous($t))->buffer->toString();
        $h[$name] = ['dtype' => $codes[$t->dtype->name], 'shape' => $t->shape->toArray(), 'data_offsets' => [strlen($data), strlen($data) + strlen($b)]];
        $data .= $b;
    }
    if ($meta) $h['__metadata__'] = array_map('strval', $meta);
    $j = json_encode($h ?: new stdClass());
    $j .= str_repeat(' ', (8 - strlen($j) % 8) % 8);
    file_put_contents($file, pack('P', strlen($j)) . $j . $data);
}

function r64(array $shape, float $scale = 1.0): Tensor
{
    $v = [];
    for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale;
    return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, $shape);
}

function i64(array $v): Tensor
{
    return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
}

/* ---- the named operations (and matmul, cross_entropy): name => [inputs, fn(Inputs) => list of outputs, attributes for grad_torch.py] ---- */
mt_srand(11);
$st0 = [];   /* the weights of each case's loss, shared by every backend */
$cases = [
    'rms_norm' => [['x' => r64([2, 3, 8]), 'w' => r64([8])], fn($i) => [new RmsNorm($i['x'], $i['w'], 1e-6)], []],
    'rms_norm_offset' => [['x' => r64([2, 3, 8]), 'w' => r64([8])], fn($i) => [new RmsNorm($i['x'], $i['w'], 1e-6, true)], []],
    'layer_norm' => [['x' => r64([3, 8]), 'w' => r64([8]), 'b' => r64([8])], fn($i) => [new LayerNorm($i['x'], $i['w'], $i['b'], 1e-5)], []],
    'softmax' => [['x' => r64([3, 7], 3)], fn($i) => [new Softmax($i['x'], -1)], []],
    'silu' => [['x' => r64([4, 6], 4)], fn($i) => [new Silu($i['x'])], []],
    'gelu' => [['x' => r64([4, 6], 4)], fn($i) => [new Gelu($i['x'])], []],
    'gelu_tanh' => [['x' => r64([4, 6], 4)], fn($i) => [new Gelu($i['x'], true)], []],
    'softplus' => [['x' => r64([4, 6], 6)], fn($i) => [new Softplus($i['x'])], []],
    'rope' => [['x' => r64([1, 2, 3, 8])], fn($i) => [new Rope($i['x'], i64([0, 5, 40]), 10000.0)], ['positions' => '0,5,40', 'theta' => 10000.0, 'rd' => 0, 'interleaved' => 0]],
    'rope_partial_pairs' => [['x' => r64([1, 2, 3, 8])], fn($i) => [new Rope($i['x'], i64([1, 2, 3]), 500.0, 4, true)], ['positions' => '1,2,3', 'theta' => 500.0, 'rd' => 4, 'interleaved' => 1]],
    'attention' => [['q' => r64([1, 4, 3, 8]), 'k' => r64([1, 2, 5, 8]), 'v' => r64([1, 2, 5, 6])], fn($i) => [new Attention($i['q'], $i['k'], $i['v'])], []],
    'attention_masked' => [['q' => r64([1, 4, 3, 8]), 'k' => r64([1, 2, 5, 8]), 'v' => r64([1, 2, 5, 6])],
        fn($i) => [new Attention($i['q'], $i['k'], $i['v'], new Less(new Reshape(new Arange(0, 3), [3, 1]) + 2, new Reshape(new Arange(0, 5), [1, 5])))], ['offset' => 2]],
    'attention_kv' => [['q' => r64([1, 3, 32]), 'k' => r64([1, 3, 16]), 'v' => r64([1, 3, 16]), 'kc' => r64([1, 2, 9, 8]), 'vc' => r64([1, 2, 9, 8])],
        fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], i64([4]), 4, 2))->results), ['pos' => 4, 'heads' => 4, 'kv_heads' => 2, 'window' => 0, 'layout' => 'heads']],
    'attention_kv_positions_window' => [['q' => r64([1, 3, 32]), 'k' => r64([1, 3, 16]), 'v' => r64([1, 3, 16]), 'kc' => r64([1, 9, 2, 8]), 'vc' => r64([1, 9, 2, 8])],
        fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], i64([4]), 4, 2, null, 3, 'positions'))->results), ['pos' => 4, 'heads' => 4, 'kv_heads' => 2, 'window' => 3, 'layout' => 'positions']],
    'gated_delta_rule' => [['q' => r64([1, 5, 2, 8]), 'k' => r64([1, 5, 2, 8]), 'v' => r64([1, 5, 4, 4]), 'a' => r64([1, 5, 4], 0.5), 'b' => r64([1, 5, 4], 0.5), 's' => r64([1, 4, 8, 4], 0.3)],
        fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['a'])), new Sigmoid($i['b']), $i['s']))->results), []],
    'gated_delta_rule_t1' => [['q' => r64([1, 1, 2, 8]), 'k' => r64([1, 1, 2, 8]), 'v' => r64([1, 1, 4, 4]), 'a' => r64([1, 1, 4], 0.5), 'b' => r64([1, 1, 4], 0.5), 's' => r64([1, 4, 8, 4], 0.3)],
        fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['a'])), new Sigmoid($i['b']), $i['s']))->results), []],
    'causal_conv1d' => [['x' => r64([1, 3, 6]), 's' => r64([1, 6, 3]), 'w' => r64([6, 4])], fn($i) => array_values((new CausalConv1d($i['x'], $i['s'], $i['w'], true))->results), []],
    'matmul' => [['a' => r64([2, 3, 4]), 'b' => r64([4, 5])], fn($i) => [new MatMul($i['a'], $i['b'])], []],
    'cross_entropy' => [['x' => r64([5, 11], 3)], fn($i) => [new CrossEntropy($i['x'], i64([0, 10, 3, 3, 7]))], ['targets' => '0,10,3,3,7']],
];
$st = []; $meta = []; $per = [];
foreach ($cases as $name => [$vals, $f, $attrs]) {
    foreach ($backends as $backend) {   /* the same in Float32 on each backend: its inputs (rounded) and gradients */
        if ($backend === 'reference') continue;
        $v32 = array_map(fn($t) => $t->dtype === DType::Float64 ? Skein\internal\reference()->compute(new Graph([new Cast($t, DType::Float32)]))[0] : $t, $vals);
        $in32 = [];
        foreach ($v32 as $k => $t) $in32[$k] = new Input($k, $t->dtype, $t->shape->toArray());
        $loss = null;
        foreach ($f($in32) as $j => $o) {
            $term = new Sum(new Mul($o, Skein\internal\reference()->compute(new Graph([new Cast($st0["$name/R/$j"] ??= r64(Skein\internal\reference()->compute(new Graph([$o]), $v32)[0]->shape->toArray()), DType::Float32)]))[0]));
            $loss = $loss === null ? $term : $loss + $term;
        }
        $gs = Skein\grad($loss, $in32);
        try {
            $g = project_for($backend)->compute(new Graph(array_values($gs) + ['loss' => $loss]), $v32);
            foreach (array_keys($in32) as $j => $k) { $per[$backend]["$name/in/$k"] = $v32[$k]; $per[$backend]["$name/grad/$k"] = $g[$j]; }
        } catch (Throwable $e) {
            echo "$name on $backend: ", $e->getMessage(), "\n";
        }
    }
    $ins = [];
    foreach ($vals as $k => $t) $ins[$k] = new Input($k, $t->dtype, $t->shape->toArray());
    $outs = $f($ins);
    $loss = null;
    foreach ($outs as $j => $o) {
        $r = $st0["$name/R/$j"] ??= r64(Skein\Project::default()->compute(new Graph([$o]), $vals)[0]->shape->toArray());
        $st["$name/R/$j"] = $r;
        $term = new Sum(new Mul($o, $r));
        $loss = $loss === null ? $term : $loss + $term;
    }
    $gs = Skein\grad($loss, $ins);
    $g = Skein\internal\reference()->compute(new Graph(array_values($gs) + ['loss' => $loss]), $vals);   /* (with the loss: a gradient need not read every input) */
    foreach (array_keys($ins) as $j => $k) { $st["$name/in/$k"] = $vals[$k]; $st["$name/grad/$k"] = $g[$j]; }
    $meta[$name] = json_encode($attrs);
}
write_safetensors("$out/ops.safetensors", $st, $meta);
foreach ($per as $backend => $t) write_safetensors("$out/ops.$backend.safetensors", $t + array_filter($st, fn($k) => str_contains($k, '/R/'), ARRAY_FILTER_USE_KEY), $meta);
echo count($cases), " operations\n";

/* ---- the tiny models: cross-entropy of a fixed sequence, the gradient of every parameter ---- */
$tokens = [5, 17, 3, 42, 8, 99, 1, 23, 64, 7, 12, 77, 31, 2, 90, 45];
$T = count($tokens);
foreach (['llama-tiny', 'qwen3_5-tiny'] as $model) {
    $dir = __DIR__ . "/../data/$model";
    foreach ($backends as $backend) {
        $P = new Parameters($dir);
        $m = Skein\models\load($dir, weights: $P);
        $logits = $m->forward($T)->outputs['logits'];
        $loss = new CrossEntropy(new Slice($logits, [[0, $T - 1]]), new Input('targets', DType::Int64, [$T - 1]));
        $data = ['tokens' => i64($tokens), 'targets' => i64(array_slice($tokens, 1))];
        $gs = Skein\grad($loss, $P->inputs);
        $g = new Graph(['loss' => $loss] + $gs);
        $pr = project_for($backend);
        $t0 = microtime(true);
        $r = array_combine(array_keys($g->outputs), $pr->compute($g, $P->values + $data));
        $ms = (microtime(true) - $t0) * 1000;
        $mt = [];
        $curve = [];
        if ($train) {   /* 50 steps of AdamW (lr 1e-3, weight decay 0.01) on the same sequence */
            $opt = new AdamW(1e-3, 0.9, 0.999, 1e-8, 0.01);
            $opt->project = $pr;
            $tg = $opt->graph($loss, $P->inputs);
            $vals = $P->values; $state = $opt->state($vals);
            for ($s = 1; $s <= 50; $s++) $curve[] = $opt->step($tg, $vals, $state, $s, $data)->value;
            $mt['curve'] = json_encode($curve);
        }
        write_safetensors("$out/$model.$backend.safetensors", $r, ['tokens' => json_encode($tokens), 'ms' => sprintf('%.1f', $ms)] + $mt);
        printf("%s %s: loss %.6f, %d gradients, %.1f ms%s\n", $model, $backend, (float)($r['loss']->buffer->device->hostAccessible ? $r['loss'] : $r['loss']->to(Buffers\CpuDevice::get()))->value, count($gs), $ms, $curve ? sprintf(', loss after 50 steps %.6f', end($curve)) : '');
    }
}
