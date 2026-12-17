<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\models\Quantized;
use Skein\safetensors\Weights;
use function Skein\safetensors\save;
use function Skein\models\load;

/** a compressed-tensors pack-quantized layer of random 4-bit weights: [dense float matrix W[N][K], file path] */
function make_pack_quantized(string $dir, string $name, int $n, int $k, int $group, bool $zeroPoints, int $seed = 1): array
{
    mt_srand($seed);
    $nb = intdiv($k, $group);
    $q = []; $zp = []; $scale = [];
    for ($r = 0; $r < $n; $r++) {
        for ($b = 0; $b < $nb; $b++) {
            $scale[$r][$b] = (mt_rand(1, 100)) / 1000.0;
            $zp[$r][$b] = $zeroPoints ? mt_rand(0, 15) : 8;
        }
        for ($c = 0; $c < $k; $c++) { $q[$r][$c] = mt_rand(0, 15); }
    }
    $w = [];
    for ($r = 0; $r < $n; $r++) for ($c = 0; $c < $k; $c++) { $w[$r][$c] = ($q[$r][$c] - $zp[$r][intdiv($c, $group)]) * $scale[$r][intdiv($c, $group)]; }
    // pack: 8 consecutive features to an int32 (feature j in nibble j), zero points 8 rows to an int32
    $packed = [];
    for ($r = 0; $r < $n; $r++) for ($j = 0; $j < $k / 8; $j++) { $v = 0; for ($i = 0; $i < 8; $i++) { $v |= $q[$r][$j * 8 + $i] << (4 * $i); } $packed[] = $v > 0x7fffffff ? $v - 0x100000000 : $v; }
    $tensors = [
        "$name.weight_packed" => Buffer::fromString(pack('l*', ...$packed))->view(DType::Int32, [$n, intdiv($k, 8)]),
        "$name.weight_scale" => Buffer::fromString(pack('g*', ...array_merge(...$scale)))->view(DType::Float32, [$n, $nb]),
        "$name.weight_shape" => Buffer::fromString(pack('q*', $n, $k))->view(DType::Int64, [2]),
    ];
    if ($zeroPoints) {
        $z = [];
        for ($g = 0; $g < $n / 8; $g++) for ($b = 0; $b < $nb; $b++) { $v = 0; for ($i = 0; $i < 8; $i++) { $v |= $zp[$g * 8 + $i][$b] << (4 * $i); } $z[] = $v > 0x7fffffff ? $v - 0x100000000 : $v; }
        $tensors["$name.weight_zero_point"] = Buffer::fromString(pack('l*', ...$z))->view(DType::Int32, [intdiv($n, 8), $nb]);
    }
    save($tensors, "$dir/w$seed.safetensors");
    return [$w, "$dir/w$seed.safetensors"];
}

foreach ([['reference', null], ['ggml', null]] as [$backend]) {
    t("quantized: compressed-tensors layer on the $backend backend (zero points, 4 blocks)", function () use ($backend) {
        if ($backend === 'ggml' && !isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
        $dir = sys_get_temp_dir() . '/bq' . getmypid() . $backend; @mkdir($dir);
        foreach ([true, false] as $zp) {
            [$w, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, $zp, $zp ? 3 : 4);
            $weights = new Weights($path);
            $x = new Input('x', DType::Float32, [1, 1, 128]);
            $g = new Graph(['y' => Quantized::linear($weights, 'layer.fc', $x, DType::Float32)]);
            $pb = new Skein\Project(prefer: 'accuracy', backend: $backend);
            $xv = []; for ($i = 0; $i < 128; $i++) $xv[] = sin($i) + 0.5;
            $got = $pb->compute($g, ['x' => F($xv, [1, 1, 128])])[0];
            $got = flat($got->buffer->device->hostAccessible ? $got : $got->to(Buffers\CpuDevice::get()));
            $want = [];
            for ($r = 0; $r < 16; $r++) { $s = 0.0; for ($c = 0; $c < 128; $c++) $s += $w[$r][$c] * $xv[$c]; $want[] = $s; }
            close($got, $want, 1e-4, "zero points: " . json_encode($zp));
        }
        array_map('unlink', glob("$dir/*")); rmdir($dir);
    });
}

t('round 90: byteLength() of a compressed-tensors weight is its stored parts\' bytes (it was null, a TypeError: an AWQ checkpoint with slots: \'auto\' or the Generator\'s batch budget failed to start)', function () {
    $dir = sys_get_temp_dir() . '/bl' . getmypid(); @mkdir($dir);
    [, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, true, 5);
    $w = new Weights($path);
    // packed 16 x 16 Int32, scales 16 x 4 Float32, shape 2 Int64, zero points 2 x 4 Int32
    check($w->byteLength('layer.fc.weight') === 16 * 16 * 4 + 16 * 4 * 4 + 2 * 8 + 2 * 4 * 4, 'bytes: ' . var_export($w->byteLength('layer.fc.weight'), true));
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});

t('round 95: a recipe\'s record w holds a compressed-tensors weight as base.weight_packed, _scale and _zero_point (Weights names it base.weight, its dequantisation: the 27B AWQ recipe multiplied a dense weight the ggml backend could not read)', function () {
    $dir = sys_get_temp_dir() . '/rq' . getmypid(); @mkdir($dir);
    [$wd, $path] = make_pack_quantized($dir, 'layer.fc', 16, 128, 32, true, 6);
    file_put_contents("$dir/probe.skein", "skein 1;\nprobe(cfg) => (x, w) => { y: linear4(x, w[\"layer.fc.weight_packed\"], w[\"layer.fc.weight_scale\"], w[\"layer.fc.weight_zero_point\"]) };\n");
    $r = new class(new Weights($path), [], DType::Float32) extends Skein\Recipe {
        public const RECIPE = 'probe.skein';
        public function go(array $t): array { return $this->call('probe', [], $t); }
    };
    $old = Skein\Recipe::$root; Skein\Recipe::$root = $dir;
    try { $o = $r->go(['x' => new Input('x', DType::Float32, [1, 128])])['outputs']; } finally { Skein\Recipe::$root = $old; }
    check($o['y']->op === Skein\Op::MatmulNbits, 'matmul_nbits: ' . $o['y']->op->value);
    $xv = []; for ($i = 0; $i < 128; $i++) $xv[] = sin($i) + 0.5;
    $got = flat((new Skein\Project(prefer: 'accuracy', backend: 'reference'))->compute(new Graph(['y' => $o['y']]), ['x' => F($xv, [1, 128])])[0]);
    $want = []; for ($row = 0; $row < 16; $row++) { $s = 0.0; for ($c = 0; $c < 128; $c++) $s += $wd[$row][$c] * $xv[$c]; $want[] = $s; }
    close($got, $want, 1e-4, 'linear4 of the record');
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});

/** llama-tiny with its linear layers quantised to AutoAWQ's GEMM layout (4 bits, groups of 32, zero points; qweight [K, N/8] with AutoAWQ's nibble order) in $dir */
function make_awq_llama(string $dir): void
{
    $src = __DIR__ . '/data/llama-tiny';
    $w = new Weights($src);
    $order = [0, 4, 1, 5, 2, 6, 3, 7];   // element k of 8 in nibble order[k]
    $out = [];
    foreach ($w->names() as $name) {
        $t = $w->get($name);
        if (!preg_match('/\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$/', $name)) { $out[$name] = $t; continue; }
        [$n, $k] = $t->shape;
        $v = array_values(unpack('g*', (new Skein\Contiguous($t))->compute()->buffer->toString()));
        $G = intdiv($k, 32);
        $q = $z = $s = [];
        for ($o = 0; $o < $n; $o++) for ($g = 0; $g < $G; $g++) {
            $blk = array_slice($v, $o * $k + $g * 32, 32);
            $lo = min(0.0, min($blk)); $hi = max(0.0, max($blk));
            $sc = ($hi - $lo) / 15 ?: 1e-3;
            $zp = (int)max(0, min(15, round(-$lo / $sc)));
            $s[$g][$o] = $sc; $z[$g][$o] = $zp;
            foreach ($blk as $j => $x) $q[$g * 32 + $j][$o] = (int)max(0, min(15, round($x / $sc) + $zp));
        }
        $pack = function (array $rows) use ($n, $order) {   // [rows][n] nibbles -> Int32 words [rows, n / 8]
            $words = [];
            foreach ($rows as $r) for ($c = 0; $c < $n; $c += 8) { $x = 0; for ($e = 0; $e < 8; $e++) $x |= $r[$c + $e] << (4 * $order[$e]); $words[] = $x > 0x7fffffff ? $x - 0x100000000 : $x; }
            return $words;
        };
        $base = substr($name, 0, -strlen('.weight'));
        $out["$base.qweight"] = Buffer::fromString(pack('l*', ...$pack($q)))->view(DType::Int32, [$k, intdiv($n, 8)]);
        $out["$base.qzeros"] = Buffer::fromString(pack('l*', ...$pack($z)))->view(DType::Int32, [$G, intdiv($n, 8)]);
        $out["$base.scales"] = (new Skein\Cast(Buffer::fromString(pack('g*', ...array_merge(...$s)))->view(DType::Float32, [$G, $n]), DType::Float16))->compute();
    }
    @mkdir($dir);
    save($out, "$dir/model.safetensors");
    $cfg = json_decode(file_get_contents("$src/config.json"), true);
    $cfg['quantization_config'] = ['quant_method' => 'awq', 'bits' => 4, 'group_size' => 32, 'zero_point' => true, 'version' => 'gemm'];
    file_put_contents("$dir/config.json", json_encode($cfg));
}

t('round 100: an AutoAWQ checkpoint held in Float16 runs on every ggml device, under prefer \'accuracy\' and \'speed\' (its weights were rounded to Float16 and widened again: no longer the block weight the products read, "a block-quantised weight that is not in host memory" for every AWQ checkpoint; under \'speed\' its products are the integer products of its blocks with a Q8_1 activation): logits as the reference backend\'s, the same greedy tokens', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    $dir = sys_get_temp_dir() . '/awq' . getmypid();
    make_awq_llama($dir);
    $toks = [5, 17, 3, 42, 8, 99, 1, 23];
    $run = function (string $backend, ?string $device, Skein\Project $p) use ($dir, $toks) {
        $m = load($dir, DType::Float16, project: $p);
        $g = new Skein\models\Generator($m, 16, ['backend' => $backend] + ($device ? ['device' => $device] : []));
        $greedy = [];
        foreach ($toks as $i => $t) { if ($i === count($toks) - 1) $g->step($t, true); else $greedy[] = $g->step($t); }
        return [flat($g->logits()), $greedy];
    };
    [$want, $wg] = $run('reference', null, P());
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        foreach (['accuracy' => 2e-3, 'speed' => 3e-2] as $prefer => $tol) {
            [$got, $gg] = $run('ggml', $d, new Skein\Project(prefer: $prefer));
            close($got, $want, $tol, "$d, prefer $prefer: last logits");
            check($gg === $wg, "$d, prefer $prefer: greedy " . json_encode($gg) . ' want ' . json_encode($wg));
        }
    }
    array_map('unlink', glob("$dir/*")); rmdir($dir);
});

t('round 101: a BFloat16 checkpoint keeps its key/value caches in Float16 when a bound of its keys and values from its weights (Llama::kvBound) is within Float16\'s range, and says so in explain(); past it, and for other dtypes, the caches keep the load dtype; Float16 caches give the Float32 caches\' tokens', function () {
    $src = __DIR__ . '/data/llama-tiny';
    $m = load($src, DType::BFloat16);
    check($m->cacheDtype === DType::Float16, 'BFloat16 llama-tiny: caches in ' . $m->cacheDtype->name);
    check(str_contains((string)$m->cacheNote, 'caches in Float16'), 'the note: ' . var_export($m->cacheNote, true));
    $b = Skein\models\Llama::kvBound(new Weights($src), Skein\models\internal\config($src));
    check($b !== null && $b > 0 && $b < 65504, "the bound $b");
    check(load($src, DType::Float32)->cacheDtype === DType::Float32 && load($src, DType::Float32)->cacheNote === null, 'Float32: Float32 caches, no note');
    // the bound past Float16's range: input_layernorm scaled up (the model's keys and values could be that large)
    $w = new Weights($src);
    $out = [];
    foreach ($w->names() as $n) $out[$n] = str_ends_with($n, 'input_layernorm.weight') ? (new Skein\Cast(new Skein\Cast($w->get($n), DType::Float32) * 1e6, $w->get($n)->dtype))->compute() : $w->get($n);
    $dir = sys_get_temp_dir() . '/kvbig' . getmypid();
    @mkdir($dir);
    save($out, "$dir/model.safetensors");
    copy("$src/config.json", "$dir/config.json");
    foreach (glob("$src/tokenizer*") as $f) copy($f, "$dir/" . basename($f));
    $big = load($dir, DType::BFloat16);
    check($big->cacheDtype === DType::BFloat16 && str_contains((string)$big->cacheNote, 'past Float16'), 'scaled: ' . $big->cacheDtype->name . ' ' . $big->cacheNote);
    // (archs round 14) the range the bound could not prove is held: the BFloat16 caches of that model give finite logits where Float16 ones overflow
    if (isset(Skein\backends()['ggml'])) {
        $gb = new Skein\models\Generator($big, 64, ['backend' => 'ggml', 'device' => Skein\backends()['ggml'][0]]);
        $gb->feed([5, 17, 3]);
        $gb->step(42, true);
        check(array_reduce(flat($gb->logits()), fn($ok, $v) => $ok && is_finite($v), true), 'the BFloat16 caches of a model whose bound is past Float16\'s range: logits are finite');
    }
    array_map('unlink', glob("$dir/*")); rmdir($dir);
    // a bias alone past Float16's range (Qwen2's k_proj and v_proj have one): the bound adds max|b|, so the caches stay BFloat16
    $out = [];
    foreach ($w->names() as $n) {
        $out[$n] = $w->get($n);
        if (preg_match('/^(model\.layers\.0\.self_attn\.v_proj)\.weight$/', $n, $mm)) $out["{$mm[1]}.bias"] = (new Skein\Cast(Buffers\Buffer::fromString(pack('g*', ...array_fill(0, $w->get($n)->shape[0], 70000.0)))->view(DType::Float32, [$w->get($n)->shape[0]]), DType::BFloat16))->compute();
    }
    @mkdir($dir);
    save($out, "$dir/model.safetensors");
    copy("$src/config.json", "$dir/config.json");
    $nb = Skein\models\Llama::kvBound(new Weights($src), Skein\models\internal\config($src));
    $bb = Skein\models\Llama::kvBound(new Weights($dir), Skein\models\internal\config($dir));
    check($nb < 65504 && $bb >= 70000 && $bb <= $nb + 70400, "the bias's bound: $nb without, $bb with");
    check(load($dir, DType::BFloat16)->cacheDtype === DType::BFloat16, 'a bias past Float16\'s range: Float16 caches');
    // a term kvBound() does not model (a fused qkv_proj: no k_proj): no bound, the checkpoint's dtype
    $out2 = [];
    foreach ($out as $n => $t) if (!str_contains($n, 'k_proj')) $out2[str_replace('v_proj', 'qkv_proj', $n)] = $t;
    save($out2, "$dir/model.safetensors");
    check(Skein\models\Llama::kvBound(new Weights($dir), Skein\models\internal\config($dir)) === null, 'no k_proj: a bound');
    array_map('unlink', glob("$dir/*")); rmdir($dir);
    if (!isset(Skein\backends()['ggml'])) return;
    $dev = Skein\backends()['ggml'][0];
    $p = new Skein\Project();
    $g = new Skein\models\Generator(load($src, DType::BFloat16, project: $p), 64, ['backend' => 'ggml', 'device' => $dev]);
    $toks = iterator_to_array($g->generate([5, 17, 3, 42], 12), false);
    check(str_contains($p->explain(), 'caches in Float16, not the checkpoint\'s BFloat16'), "explain() does not say why the caches are Float16:\n" . $p->explain());
    $f32 = new Skein\models\Llama(new Weights($src), Skein\models\internal\config($src), DType::Float32, cacheDtype: DType::Float32, numerics: 'auto', weightDtype: DType::BFloat16);
    $g32 = new Skein\models\Generator($f32, 64, ['backend' => 'ggml', 'device' => $dev]);
    check(iterator_to_array($g32->generate([5, 17, 3, 42], 12), false) === $toks, 'Float16 caches: other tokens than Float32 caches');
});

/** qwen3_5-tiny with in_proj_qkv, in_proj_z and out_proj of its linear attention layers quantised to compressed-tensors' pack-quantized layout (4 bits, groups of $group, zero points) in $dir */
function make_pack_qwen35(string $dir, int $group): void
{
    $src = __DIR__ . '/data/qwen3_5-tiny';
    $w = new Weights($src);
    $out = [];
    foreach ($w->names() as $name) {
        $t = $w->get($name);
        if (!preg_match('/linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$/', $name)) { $out[$name] = $t; continue; }
        [$n, $k] = $t->shape;
        $v = array_values(unpack('g*', (new Skein\Contiguous($t))->compute()->buffer->toString()));
        $G = intdiv($k, $group);
        $q = $z = $s = [];
        for ($o = 0; $o < $n; $o++) for ($g = 0; $g < $G; $g++) {
            $blk = array_slice($v, $o * $k + $g * $group, $group);
            $lo = min(0.0, min($blk)); $hi = max(0.0, max($blk));
            $sc = ($hi - $lo) / 15 ?: 1e-3;
            $zp = (int)max(0, min(15, round(-$lo / $sc)));
            $s[$o][$g] = $sc; $z[$o][$g] = $zp;
            foreach ($blk as $j => $x) $q[$o][$g * $group + $j] = (int)max(0, min(15, round($x / $sc) + $zp));
        }
        $word = function (array $nib) { $x = 0; foreach ($nib as $e => $v) $x |= $v << (4 * $e); return $x > 0x7fffffff ? $x - 0x100000000 : $x; };
        $packed = $zw = [];
        for ($o = 0; $o < $n; $o++) for ($c = 0; $c < $k; $c += 8) $packed[] = $word(array_slice($q[$o], $c, 8));
        for ($o = 0; $o < $n; $o += 8) for ($g = 0; $g < $G; $g++) $zw[] = $word(array_map(fn($r) => $z[$o + $r][$g], range(0, 7)));
        $base = substr($name, 0, -strlen('.weight'));
        $out["$base.weight_packed"] = Buffer::fromString(pack('l*', ...$packed))->view(DType::Int32, [$n, intdiv($k, 8)]);
        $out["$base.weight_scale"] = Buffer::fromString(pack('g*', ...array_merge(...$s)))->view(DType::Float32, [$n, $G]);
        $out["$base.weight_zero_point"] = Buffer::fromString(pack('l*', ...$zw))->view(DType::Int32, [intdiv($n, 8), $G]);
        $out["$base.weight_shape"] = Buffer::fromString(pack('q*', $n, $k))->view(DType::Int64, [2]);
    }
    @mkdir($dir);
    save($out, "$dir/model.safetensors");
    copy("$src/config.json", "$dir/config.json");
}

t('ternary round 3: a Qwen3.5 checkpoint with its value heads grouped (Hugging Face\'s order) loads with them reordered to the tiled order (Qwen3_5::tiled(): ggml-cuda runs the delta rule of a chunk on its tensor cores in that order) and is the same model: the logits of a prompt fed in chunks and of a step after it are the grouped order\'s (SKEIN_GDN_GROUPED=1), with dense weights and 4-bit compressed-tensors ones, on the reference backend and ggml', function () {
    $tmp = sys_get_temp_dir() . '/gdnt' . getmypid();
    make_pack_qwen35($tmp, 16);
    $exp = json_decode(file_get_contents(__DIR__ . '/data/qwen3_5-tiny/expected.json'), true);
    $backends = isset(Skein\backends()['ggml']) ? ['reference', 'ggml'] : ['reference'];
    foreach (['dense' => __DIR__ . '/data/qwen3_5-tiny', 'pack-quantized' => $tmp] as $what => $dir) {
        foreach ($backends as $backend) {
            $run = function (bool $grouped) use ($dir, $backend, $exp) {
                putenv($grouped ? 'SKEIN_GDN_GROUPED=1' : 'SKEIN_GDN_GROUPED');
                try { $m = mload($dir, $backend); } finally { putenv('SKEIN_GDN_GROUPED'); }
                $g = new Skein\models\Generator($m, 16, ['backend' => $backend, 'prefillChunk' => 4]);
                $g->feed(array_slice($exp['tokens'], 0, -1));
                $g->step(end($exp['tokens']), true);
                return [$m, flat($g->logits())];
            };
            [$mg, $lg] = $run(true);
            [$mt, $lt] = $run(false);
            $p = 'model.layers.0.linear_attn.';
            check(!isset($mg->config['linear_value_order']) && ($mt->config['linear_value_order'] ?? null) === 'tiled', "$what: the order " . json_encode($mt->config['linear_value_order'] ?? null));
            check($mt->weights->variant($p . 'dt_bias') !== '' && $mt->weights->variant($p . ($what === 'dense' ? 'out_proj.weight' : 'out_proj.weight_zero_point')) !== '', "$what: the reordered tensors");
            close($lt, $lg, $backend === 'ggml' ? 1e-3 : 1e-5, "$what on $backend: tiled against grouped");
        }
    }
    // the reorder itself: value head i Hk + h of the tiled order is head h r + i of the grouped (Hk 2, r 2: heads 0 2 1 3)
    $w = new Weights(__DIR__ . '/data/qwen3_5-tiny');
    [$wt] = Skein\models\Qwen3_5::tiled($w, json_decode(file_get_contents(__DIR__ . '/data/qwen3_5-tiny/config.json'), true), 'model.');
    $a = flat($w->get('model.layers.0.linear_attn.in_proj_a.weight'));
    check(flat($wt->get('model.layers.0.linear_attn.in_proj_a.weight')) === [...array_slice($a, 0, 64), ...array_slice($a, 128, 64), ...array_slice($a, 64, 64), ...array_slice($a, 192, 64)], 'in_proj_a rows 0 2 1 3');
    array_map('unlink', glob("$tmp/*")); rmdir($tmp);
});

t('ternary round 5: the zero points of a reordered 4-bit layer are repacked from the file\'s tensor and kept under its key, not under the order\'s: round 3 kept the repack of the reordered zero points under the order\'s key, round 5 reorders the repack in the graph, and read through the same key a cache directory from round 3 gave zero points reordered twice (Qwen3.8-27B AWQ: 21 of 660 greedy tokens equal to vLLM\'s)', function () {
    $dir = sys_get_temp_dir() . '/zr' . getmypid(); @mkdir($dir);
    $cache = "$dir/cache";
    $old = getenv('SKEIN_STD_CACHE_DIR');
    putenv("SKEIN_STD_CACHE_DIR=$cache");
    try {
        // 256 rows of 1024 in groups of 32: 4 KB of repacked zero points, the size derived() keeps in the cache directory
        [, $path] = make_pack_quantized($dir, 'l', 256, 1024, 32, true, 5);
        $w = new Weights($path);
        $order = range(15, 0, -1);   // 16 blocks of 16 rows, reversed (2 packed rows a block of the zero points)
        $r = $w->reordered(['l.weight_packed' => [0, 16, $order], 'l.weight_zero_point' => [0, 2, $order]]);
        $z = flat(new Skein\Cast(Quantized::operands($w, 'l', DType::Float32)[2], DType::Int32));
        $files = glob("$cache/*.bin");
        $zr = flat(new Skein\Cast(Quantized::operands($r, 'l', DType::Float32)[2], DType::Int32));
        $want = [];
        foreach ($order as $blk) $want = [...$want, ...array_slice($z, $blk * 16 * 32, 16 * 32)];
        check($zr === $want, 'the reordered layer\'s zero points are the file\'s, reordered once');
        check(count($files) === 1 && glob("$cache/*.bin") === $files, 'one repack of the zero points in the cache directory, the file\'s: ' . count(glob("$cache/*.bin")) . ' files');
    } finally {
        $old === false ? putenv('SKEIN_STD_CACHE_DIR') : putenv("SKEIN_STD_CACHE_DIR=$old");
        array_map('unlink', glob("$cache/*") ?: []); @rmdir($cache);
        array_map('unlink', glob("$dir/*.safetensors") ?: []); @rmdir($dir);
    }
});

t('archs round 14: kvBound covers hybrid layers (a layer without self-attention is skipped; a layer with a key projection but no value projection, or a fused one, gives null) and offset norms (config norm_offset, else the family\'s default: the gain is |1 + w|), and the bound of a file is learned once (Tune::kvBound: the second load computes nothing)', function () {
    $src = __DIR__ . '/data/llama-tiny';
    $w = new Weights($src);
    $c = Skein\models\internal\config($src);
    $b0 = Skein\models\Llama::kvBound($w, $c);
    check($b0 !== null && $b0 > 0, "the bound $b0");
    $bo = Skein\models\Llama::kvBound($w, $c, 'model.', true);
    check($bo !== null && abs($bo - $b0) > 1e-6, "an offset norm's bound differs: $bo, $b0");
    check(Skein\models\Llama::kvBound($w, ['norm_offset' => false] + $c, 'model.', true) === $b0, 'config norm_offset false wins over the family default');
    $dir = sys_get_temp_dir() . '/kvhyb' . getmypid();
    @mkdir($dir);
    $without = function (string $drop) use ($w, $dir, $src) {
        $out = [];
        foreach ($w->names() as $n) if (!preg_match($drop, $n)) $out[$n] = $w->get($n);
        save($out, "$dir/model.safetensors");
        return new Weights($dir);
    };
    $hy = Skein\models\Llama::kvBound($without('/^model\.layers\.0\.self_attn\./'), $c);   // layer 0: no self-attention at all (a linear-attention layer)
    check($hy !== null && $hy <= $b0 + 1e-9, "a layer without self-attention is skipped: $hy of $b0");
    check(Skein\models\Llama::kvBound($without('/^model\.layers\.0\.self_attn\.v_proj/'), $c) === null, 'a key projection without a value projection: no bound');
    check(Skein\models\Llama::kvBound($without('/^model\.layers\.0\.self_attn\.[kv]_proj/'), $c) === null, 'queries without keys and values: no bound (a packed layout, not a guess)');
    check(Skein\models\Llama::kvBound($without('/^model\.layers\.0\.self_attn\.[kv]_proj/'), $c, 'model.', false, true) !== null, 'Gemma 4 (values unit-normed): such a layer reads another layer\'s cache: skipped');
    array_map('unlink', glob("$dir/*")); rmdir($dir);
    $f = sys_get_temp_dir() . '/kvtune' . getmypid() . '.json';
    $old = getenv('SKEIN_TUNE'); putenv("SKEIN_TUNE=$f");
    $calls = 0;
    $a = Skein\models\Tune::kvBound('k1', function () use (&$calls) { $calls++; return 12.5; });
    $b = Skein\models\Tune::kvBound('k1', function () use (&$calls) { $calls++; return 99.0; });
    check($a === 12.5 && $b === 12.5 && $calls === 1, "learned once: $a, $b, $calls computations");
    check(Skein\models\Tune::kvBound('k2', fn() => null) === null && !isset(Skein\models\Tune::read($f)['kv_bounds']['k2']), 'an unknown layout is not cached');
    $old === false ? putenv('SKEIN_TUNE') : putenv("SKEIN_TUNE=$old");
    @unlink($f); @unlink("$f.lock");
});

t('compressed-tensors with weight_g_idx (activation order): a real permutation is refused, the identity (consecutive groups) is accepted (it was loaded and read as consecutive groups: silently wrong results)', function () {
    $dir = sys_get_temp_dir() . '/gidx' . getmypid(); @mkdir($dir);
    try {
        [, $path] = make_pack_quantized($dir, 'l', 16, 128, 32, true, 7);
        $base = [];
        $w0 = new Weights($path);
        foreach (['weight_packed', 'weight_scale', 'weight_shape', 'weight_zero_point'] as $n) $base["l.$n"] = $w0->stored("l.$n");
        $ident = range(0, 127); $ident = array_map(fn($i) => intdiv($i, 32), $ident);
        $perm = $ident; [$perm[0], $perm[100]] = [$perm[100], $perm[0]];
        foreach (['identity' => $ident, 'permuted' => $perm] as $what => $g) {
            save($base + ['l.weight_g_idx' => Buffer::fromString(pack('l*', ...$g))->view(DType::Int32, [128])], "$dir/$what.safetensors");
            $w = new Weights("$dir/$what.safetensors");
            $err = null;
            try { Quantized::operands($w, 'l', DType::Float32); } catch (\RuntimeException $e) { $err = $e->getMessage(); }
            if ($what === 'identity') check($err === null, "identity g_idx refused: $err");
            else check($err !== null && str_contains($err, 'compressed-tensors with weight_g_idx (actorder group) is not supported yet'), "permuted g_idx: " . json_encode($err));
        }
    } finally {
        array_map('unlink', glob("$dir/*") ?: []); @rmdir($dir);
    }
});
