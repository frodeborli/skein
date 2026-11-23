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

t('round 94: Skein\lang\build: a record field given as a Closure is called when the recipe first reads it, and only then (a checkpoint\'s tensors converted on demand); an exception it throws is the build\'s; r[key] = v replaces a field of a record (a key known when building, computed too), a field it lacks is an error', function () {
    $called = [];
    $w = ['a' => function () use (&$called) { $called[] = 'a'; return lang_rand([3], 1); }, 'b' => function () use (&$called) { $called[] = 'b'; return lang_rand([3], 2); }];
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['w' => $w], 'skein 1; (w) => { y: w["a"] * 2.0 }');
    check($called === ['a'], 'only the field read: ' . json_encode($called));
    check(json_encode($b['outputs']['y']->compute()->toArray()) === json_encode(array_map(fn($v) => $v * 2, lang_rand([3], 1)->toArray())), 'its value');
    $e = null;
    try { Skein\lang\build(__DIR__ . '/x.skein', ['w' => ['a' => fn() => throw new \RuntimeException('no such file')]], 'skein 1; (w) => { y: w.a }'); } catch (\Throwable $t) { $e = $t; }
    check($e instanceof \RuntimeException && $e->getMessage() === 'no such file', 'the Closure\'s exception: ' . ($e ? get_class($e) . ' ' . $e->getMessage() : 'none'));
    // (regression: a lazy field read through brackets, keyed(), gave no value)
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['s' => ['p.0' => fn() => lang_rand([2], 3), 'p.1' => fn() => lang_rand([2], 4)]],
        'skein 1; (s) => { let r = s; foreach sequential (range(2) as l) { r[`p.${l}`] = r[`p.${l}`] + 1.0; } { out: r } }');
    check(array_keys($b['outputs']) === ['out.p.0', 'out.p.1'], 'the record\'s fields as outputs: ' . implode(',', array_keys($b['outputs'])));
    check(abs($b['outputs']['out.p.1']->compute()->toArray()[0] - (lang_rand([2], 4)->toArray()[0] + 1.0)) < 1e-6, 'the field replaced');
    $e = null;
    try { Skein\lang\build(__DIR__ . '/x.skein', ['s' => ['a' => lang_rand([2], 3)]], 'skein 1; (s) => { let r = s; r["b"] = 1.0; { out: r } }'); } catch (\Throwable $t) { $e = $t->getMessage(); }
    check($e !== null && str_contains($e, "no field 'b'"), 'a field it lacks: ' . $e);
});

t('round 94: what a recipe lowers to stays what a backend recognises: values known when building stay known through a foreach over a list (zeros() of a size from it), a conversion to the dtype a value has adds no cast, x[a to b] with a step is a slice; explain names the named operations; checks => false leaves positions unchecked', function () {
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['x' => new Input('x', DType::Float32, [4])],
        'skein 1; (x: f32[n]) => { let sizes = foreach (["a", "b", "a"] as s) => s == "a" ? 1 : 4; { y: zeros([sum(sizes)], f32), z: f32(x), v: x[1 to 3] } }');
    check($b['outputs']['y']->shape->toArray() === [6], 'zeros of a known size: ' . json_encode($b['outputs']['y']->shape->toArray()));
    check($b['outputs']['z']->op !== Skein\Op::Cast, 'f32 of Float32: ' . $b['outputs']['z']->op->value);
    check($b['outputs']['v']->op === Skein\Op::Slice, 'a range: ' . $b['outputs']['v']->op->value);
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['x' => new Input('x', DType::Float32, [2, 8]), 'w' => new Input('w', DType::Float32, [8])], 'skein 1; (x: f32[r, d], w: f32[d]) => { y: rmsNorm(x, w, 1e-6) }', ['explain' => true]);
    check($b['outputs']['y']->op === Skein\Op::RmsNorm, 'rmsNorm lowered: ' . $b['outputs']['y']->op->value);
    check(str_contains(json_encode($b['notes']), 'rmsNorm 1'), 'explain: ' . json_encode($b['notes']));
    // (regressions, the recipe's 10x slower decode: a product lifted to [1, in, out] copied its weight at every run; argmax's positions as a constant hid it from ggml-cuda's argmax)
    $b = Skein\lang\build(__DIR__ . '/x.skein', ['x' => new Input('x', DType::Float32, [2, 8]), 'w' => new Input('w', DType::Float32, [4, 8])], 'skein 1; (x: f32[r, d], w: f32[o, d]) => { y: x @ w.transpose(), a: foreach (x as row) => argmax(row) }');
    $y = $b['outputs']['y'];
    check($y->op === Skein\Op::Matmul && $y->operands[1]->op === Skein\Op::Permute && $y->operands[1]->operands[0] instanceof Input, 'x @ w.transpose(): ' . $y->op->value . '(' . implode(', ', array_map(fn($o) => $o instanceof Input ? 'input' : $o->op->value, $y->operands)) . ')');
    $ops = []; $walk = function ($e) use (&$walk, &$ops) { if (!($e instanceof Skein\Expression) || $e instanceof Input) return; $ops[] = $e->op; foreach ($e->operands as $o) $walk($o); };
    $walk($b['outputs']['a']);
    check(in_array(Skein\Op::Arange, $ops, true), 'argmax reads arange(0, n)');
    $src = 'skein 1; (x: f32[n], i: i64[m]) => { y: x[i] }';
    $in = ['x' => new Input('x', DType::Float32, [5]), 'i' => new Input('i', DType::Int64, [3])];
    check(count(Skein\lang\build(__DIR__ . '/x.skein', $in, $src)['checks']) === 1 && count(Skein\lang\build(__DIR__ . '/x.skein', $in, $src, ['checks' => false])['checks']) === 0, 'checks => false: no run checks');
});

t('round 94: Skein\lang\signatures() gives a recipe\'s top-level functions (doc, parameters, the returned lambda\'s parameters); tools/gen-facades.php --check passes (the committed facades are what the recipes generate)', function () {
    $root = dirname(__DIR__, 4);
    $s = Skein\lang\signatures($root . '/models/llm/qwen3_5.skein');
    $names = array_column($s['functions'] ?? $s, 'name');
    check(in_array('decoder', $names, true) && in_array('states', $names, true), 'the functions: ' . json_encode($names));
    $argv = ['gen-facades.php', '--check'];
    ob_start();
    $stale = include $root . '/tools/gen-facades.php';
    $out = ob_get_clean();
    check($stale === 0, 'gen-facades --check: ' . $out);
});

t('round 94: Skein\lang\build numerics => llama.cpp: a product whose weight is read from Q4_K blocks (through its cast and transpose) reads its activation quantised to Q8_1 and back, once for the products that share it, as skein-std\'s model classes write it; numerics exact (the default) and a Float32 weight leave it as it is', function () {
    $q = new Skein\Quantized(Buffer::fromString(str_repeat("\0", 144 * 2))->view(DType::UInt8, [288]), 'q4_k', [2, 256]);
    $w = ['a' => new Skein\Cast($q, DType::Float32), 'b' => new Skein\Cast($q, DType::Float32), 'f' => lang_rand([2, 256], 3)];
    $x = new Input('x', DType::Float32, [1, 256]);
    $src = 'skein 1; (x: f32[r, d], w) => { a: x @ w.a.transpose(), b: x @ w.b.transpose(), f: x @ w.f.transpose() }';
    $act = fn($e) => $e->operands[0];
    $o = Skein\lang\build(__DIR__ . '/x.skein', ['x' => $x, 'w' => $w], $src, ['numerics' => 'llama.cpp'])['outputs'];
    check($act($o['a'])->op === Skein\Op::Cast && $act($o['a'])->operands[0]->op === Skein\Op::Cast && $act($o['a'])->operands[0]->operands[0] === $x, 'cast(cast(x, q8_1), f32)');
    check($act($o['a']) === $act($o['b']), 'one quantisation for both products');
    check($act($o['f']) === $x, 'a Float32 weight: x as it is');
    $o = Skein\lang\build(__DIR__ . '/x.skein', ['x' => $x, 'w' => $w], $src)['outputs'];
    check($act($o['a']) === $x, 'numerics exact: x as it is');
});

t('round 94: Qwen3.5 as a recipe (models/llm/qwen3_5.skein through the generated Skein\Llm\Qwen3_5) gives the class\'s greedy tokens: 2 rows in slots of the pools, a prompt at position 0, then single-token steps, on the reference backend (QWEN35_DIR; runs/r94/qwen-recipe.php gates the 0.8B and the 27B Q4_K_M on ggml-cuda)', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/config.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    ini_set('memory_limit', '-1');
    $proj = new Skein\Project(prefer: 'accuracy');
    $model = Skein\models\load($d, DType::Float32, project: $proj);
    $model->cacheLayout = 'positions';
    $llm = new Skein\Llm\Qwen3_5($model->weights, $model->config, $model->weightDtype, $model->cacheDtype);
    [$b, $t, $cap, $steps] = [2, 3, 16, 3];
    $I = fn(array $v, array $s) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $s);
    $tok = [9419, 3841, 315, 760, 6412, 1061];
    $slots = $I([1, 0], [$b]);
    $gP = $model->decoder($cap, true, 0, $b);
    $pin = [];
    foreach ($model->stateSpec($cap) as $k => [$sdt, $shape]) { $shape[0] = $b; $pin[$k] = (new Skein\Full($shape, 0.0, $sdt))->compute(); }
    $g = [$t => $llm->step($b, $t, $cap, $b), 1 => $llm->step($b, 1, $cap, $b)];
    $rin = $llm->newState($cap, $b);
    foreach ([$gP, ...$g] as $x) $proj->add($x, backend: 'reference');
    $run = function (bool $recipe, array $tokens, int $tt, int $pos) use ($proj, $gP, $g, &$pin, &$rin, $slots, $I, $b) {
        $in = ['tokens' => $I($tokens, [$b, $tt]), 'positions' => $I([$pos, $pos], [$b]), 'slots' => $slots];
        $next = (new Buffer(8 * $b))->view(DType::Int64, [$b]);
        $into = ['next' => $next];
        foreach ($recipe ? $rin : $pin as $k => $v) $into["out.$k"] = $v;
        $proj->computeInto($recipe ? $g[$tt] : $gP, $into, $in + ($recipe ? $rin : $pin));
        return $next->toArray();
    };
    $seq = [];
    foreach ([false, true] as $recipe) {
        $out = [];
        $next = $run($recipe, $tok, $t, 0);
        for ($s = 0; $s < $steps; $s++) { $out[] = $next; $next = $run($recipe, $next, 1, $t + $s); }
        $seq[] = $out;
    }
    check($seq[0] === $seq[1], 'class ' . json_encode($seq[0]) . ' recipe ' . json_encode($seq[1]));
});
