<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Attention, Input, MatMul, Maximum, Mean, Parameter, Permute, Reshape, RmsNorm, Silu};
use Skein\train\{AdamW, Trainer};

/** round 94: values of a fixed seed in [-scale, scale] */
function lang_rand(array $shape, int $seed, float $scale = 0.5): Buffers\Tensor
{
    mt_srand($seed);
    return Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000 * $scale, range(1, array_product($shape)))))->view(DType::Float32, $shape);
}

/** the losses of $steps AdamW steps on one batch, on the reference backend */
function lang_losses(Skein\Expression $y, Buffers\Tensor $x, Buffers\Tensor $target, int $steps): array
{
    $tr = new Trainer($y, loss: fn($out, $b) => new Mean(($out - $b['target']) * ($out - $b['target'])), optimizer: new AdamW(lr: 0.01), backend: 'reference', project: P());
    $l = [];
    for ($i = 0; $i < $steps; $i++) $l[] = $tr->step(['x' => $x, 'target' => $target]);
    return $l;
}

function lang_same(array $a, array $b, float $tol): bool
{
    if (count($a) !== count($b)) return false;
    foreach ($a as $i => $v) if (abs($v - $b[$i]) > $tol * max(1.0, abs($b[$i]))) return false;
    return true;
}

t('round 94: a SkeinLang recipe built into Expressions (Skein\lang\build) with Parameters as its weights trains as the same model built in PHP: a two-layer perceptron from scratch, the same losses step by step; the Trainer finds the recipe\'s Parameters by their names', function () {
    $mk = fn() => ['fc1.weight' => new Parameter(lang_rand([16, 8], 1), 'fc1.weight'), 'fc1.bias' => new Parameter(lang_rand([16], 2), 'fc1.bias'),
        'fc2.weight' => new Parameter(lang_rand([4, 16], 3), 'fc2.weight'), 'fc2.bias' => new Parameter(lang_rand([4], 4), 'fc2.bias')];
    $x = new Input('x', DType::Float32, [6, 8]);
    $P = $mk();
    $y = Skein\lang\build(__DIR__ . '/data/lang/mlp.skein', ['x' => $x, 'w' => $P])['outputs']['y'];
    check(array_keys(Skein\nn\parameters($y)) === ['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias'], 'the parameters: ' . implode(',', array_keys(Skein\nn\parameters($y))));
    $Q = $mk();
    $yp = new MatMul(new Maximum(new MatMul($x, new Permute($Q['fc1.weight'], [1, 0])) + $Q['fc1.bias'], 0.0), new Permute($Q['fc2.weight'], [1, 0])) + $Q['fc2.bias'];
    $xv = lang_rand([6, 8], 5, 1.0); $tv = lang_rand([6, 4], 6, 1.0);
    $a = lang_losses($y, $xv, $tv, 20); $b = lang_losses($yp, $xv, $tv, 20);
    check(lang_same($a, $b, 1e-6), 'losses ' . json_encode($a) . ' against ' . json_encode($b));
    check($a[19] < $a[0] * 0.5, 'the loss falls: ' . $a[0] . ' -> ' . $a[19]);
    check(json_encode($P['fc2.bias']->value->toArray()) === json_encode($Q['fc2.bias']->value->toArray()), 'the trained values are the same');
});

/** the PHP twin of tests/data/lang/block.skein */
function lang_block_php(Skein\Expression $x, array $w, int $t, int $n, int $h, float $eps): Skein\Expression
{
    $d = intdiv($n, $h);
    $lin = fn($a, $wt) => new MatMul($a, new Permute($wt, [1, 0]));
    $hd = fn($a) => new Reshape(new Permute(new Reshape($a, [$t, $h, $d]), [1, 0, 2]), [1, $h, $t, $d]);
    $a = new RmsNorm($x, $w['attn_norm'], $eps);
    $o = new Attention($hd($lin($a, $w['wq'])), $hd($lin($a, $w['wk'])), $hd($lin($a, $w['wv'])), causal: true);
    $r = $x + $lin(new Reshape(new Permute(new Reshape($o, [$h, $t, $d]), [1, 0, 2]), [$t, $n]), $w['wo']);
    $m = new RmsNorm($r, $w['mlp_norm'], $eps);
    return $r + $lin(new Silu($lin($m, $w['w_gate'])) * $lin($m, $w['w_up']), $w['w_down']);
}

/** the block's weights (n = 16, 2 heads, MLP 32) as Parameters, or as given values */
function lang_block_weights(int $seed): array
{
    $s = ['attn_norm' => [16], 'wq' => [16, 16], 'wk' => [16, 16], 'wv' => [16, 16], 'wo' => [16, 16], 'mlp_norm' => [16], 'w_gate' => [32, 16], 'w_up' => [32, 16], 'w_down' => [16, 32]];
    $w = [];
    foreach ($s as $k => $shape) $w[$k] = str_ends_with($k, 'norm') ? (new Skein\Cast(lang_rand($shape, $seed++, 0.1) + 1.0, DType::Float32))->compute() : lang_rand($shape, $seed++, 0.25);
    return $w;
}

$GLOBALS['lang_block_src'] = 'skein 1; use "block.skein" block; block({ heads: 2, eps: 1e-6 })';

t('round 94: a transformer block in SkeinLang (rmsNorm, causal attention, SwiGLU) trains as its PHP twin: the same losses step by step within Float32 rounding; fine-tuning starts from a checkpoint\'s values (Parameters made of the loaded tensors)', function () {
    $x = new Input('x', DType::Float32, [5, 16]);
    $vals = lang_block_weights(10);
    $P = [];
    foreach ($vals as $k => $v) $P[$k] = new Parameter($v, $k);
    $y = Skein\lang\build(__DIR__ . '/data/lang/driver.skein', ['x' => $x, 'w' => $P], $GLOBALS['lang_block_src'])['outputs']['y'];
    $Q = [];   /* (a Parameter trains its own tensor in place: the twin's from a second copy) */
    foreach (lang_block_weights(10) as $k => $v) $Q[$k] = new Parameter($v, $k);
    $yp = lang_block_php($x, $Q, 5, 16, 2, 1e-6);
    $xv = lang_rand([5, 16], 30, 1.0); $tv = lang_rand([5, 16], 31, 1.0);
    $a = lang_losses($y, $xv, $tv, 15); $b = lang_losses($yp, $xv, $tv, 15);
    check(lang_same($a, $b, 1e-5), 'losses ' . json_encode($a) . ' against ' . json_encode($b));
    check($a[14] < $a[0], 'the loss falls: ' . $a[0] . ' -> ' . $a[14]);
    // fine-tuning: the trained weights saved as a checkpoint, loaded, made Parameters by name, trained on: the recipe's losses go on from there
    $dir = sys_get_temp_dir() . '/skein-lang-' . getmypid() . '.safetensors';
    Skein\save(array_map(fn($p) => $p->value, $P), $dir);
    $loaded = Skein\load($dir)->outputs;
    @unlink($dir);
    $F = [];
    foreach ($loaded as $k => $e) $F[$k] = new Parameter($e->compute(), $k);   /* (read-only mapped numbers: the Parameter copies them; it failed at the first step) */
    $yf = Skein\lang\build(__DIR__ . '/data/lang/driver.skein', ['x' => $x, 'w' => $F], $GLOBALS['lang_block_src'])['outputs']['y'];
    $c = lang_losses($yf, $xv, $tv, 3);
    check(abs($c[0] - $a[14]) < 0.2 * $a[14] + 1e-6 && $c[0] < $a[0], 'fine-tuning starts near where training ended: ' . $c[0] . ' (trained to ' . $a[14] . ', started at ' . $a[0] . ')');
});

t('round 94: LoRA on a SkeinLang recipe: a weight given as an Expression (the frozen checkpoint tensor + B A * alpha / r, A and B Parameters) needs no change in the recipe; only A and B train, the frozen weights stay, and the losses equal the PHP twin\'s with the same adapters', function () {
    $x = new Input('x', DType::Float32, [5, 16]);
    $vals = lang_block_weights(40);
    $adapt = function () use ($vals) {
        $w = $vals; $ad = [];
        foreach (['wq', 'wv'] as $k) {
            $A = new Parameter(lang_rand([4, 16], 50 + strlen($k), 0.1), "lora.$k.A");
            $B = new Parameter((new Skein\Cast(lang_rand([16, 4], 60, 0.0), DType::Float32))->compute(), "lora.$k.B");
            $ad[$k] = [$A, $B];
            $w[$k] = $vals[$k] + new MatMul($B, $A) * (8.0 / 4);
        }
        return [$w, $ad];
    };
    [$w, $ad] = $adapt();
    $y = Skein\lang\build(__DIR__ . '/data/lang/driver.skein', ['x' => $x, 'w' => $w], $GLOBALS['lang_block_src'])['outputs']['y'];
    check(array_keys(Skein\nn\parameters($y)) == ['lora.wq.A', 'lora.wq.B', 'lora.wv.A', 'lora.wv.B'] || count(Skein\nn\parameters($y)) === 4, 'only the adapters are Parameters: ' . implode(',', array_keys(Skein\nn\parameters($y))));
    [$w2, $ad2] = $adapt();
    $yp = lang_block_php($x, $w2, 5, 16, 2, 1e-6);
    $xv = lang_rand([5, 16], 70, 1.0); $tv = lang_rand([5, 16], 71, 1.0);
    $before = $vals['wq']->toArray();
    $a = lang_losses($y, $xv, $tv, 10); $b = lang_losses($yp, $xv, $tv, 10);
    check(lang_same($a, $b, 1e-5), 'losses ' . json_encode($a) . ' against ' . json_encode($b));
    check($a[9] < $a[0], 'the loss falls: ' . $a[0] . ' -> ' . $a[9]);
    check(json_encode($vals['wq']->toArray()) === json_encode($before), 'the frozen weight is unchanged');
    check(json_encode($ad['wq'][1]->value->toArray()) !== json_encode(array_fill(0, 16, array_fill(0, 4, 0.0))), 'B trained (it started at zero)');
});

t('round 94: Skein\lang\build: a record argument is the recipe\'s w[...] by literal name, a missing one is the recipe\'s error with "did you mean"; a script that is not a function of arguments says so; the run checks of a bracket read come back as Expressions with their message', function () {
    $x = new Input('x', DType::Float32, [6, 8]);
    $w = ['fc1.weight' => lang_rand([16, 8], 1), 'fc1.bias' => lang_rand([16], 2), 'fc2.weight' => lang_rand([4, 16], 3), 'fc2_bias' => lang_rand([4], 4)];
    $e = null;
    try { Skein\lang\build(__DIR__ . '/data/lang/mlp.skein', ['x' => $x, 'w' => $w]); } catch (\Throwable $t) { $e = $t->getMessage(); }
    check($e !== null && str_contains($e, "no field 'fc2.bias'") && str_contains($e, 'did you mean'), 'a missing weight: ' . $e);
    $e = null;
    try { Skein\lang\build(__DIR__ . '/x.skein', ['x' => $x], 'skein 1; 3'); } catch (\Throwable $t) { $e = $t->getMessage(); }
    check($e !== null && str_contains($e, 'not a function'), 'not a function: ' . $e);
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['x' => new Input('x', DType::Float32, [5]), 'i' => new Input('i', DType::Int64, [3])], 'skein 1; (x: f32[n], i: i64[m]) => { y: x[i] }');
    check(count($b['checks']) === 1 && str_contains($b['checks'][0]['message'], 'out of bounds for length 5') && str_contains($b['checks'][0]['message'], '{value}'), 'the check: ' . json_encode(array_map(fn($c) => $c['message'], $b['checks'])));
    $in = ['x' => lang_rand([5], 9), 'i' => Buffer::fromString(pack('q*', 4, 0, 7))->view(DType::Int64, [3])];
    $bad = $b['checks'][0]['bad']->compute(['i' => $in['i']])->toArray();
    check($bad === [false, false, true], 'bad where the position is out of bounds: ' . json_encode($bad));
    check($b['checks'][0]['value']->compute(['i' => $in['i']])->toArray()[2] === 7, 'the value its message names');
});
