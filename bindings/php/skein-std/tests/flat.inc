<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use function Skein\models\load;

/** (compiler 4, item 1+4) a model's flat decoder (flatDecoder(): every sequence's tokens in one row) on $p against its slot decoder (decoder()
 *  with slots, one sequence a call) on the reference backend: two sequences of 7 and 3 prompt tokens in slots 1 and 3 of 5, padding rows at the spare slot 4, then three
 *  decode steps of both together. Returns the largest difference of the logits. $padSlot: the padding rows' slot (default the spare one) */
function flat_against_slots(string $dir, Skein\Project $p, ?int $padSlot = null, array $settings = [], ?Buffers\DType $dt = null, ?string $recipe = null): float
{
    $m = load($dir, $dt, project: $p, settings: $settings, recipe: $recipe);   // ($recipe: a RecipeLM, the recipe alone, against the class)
    $ref = Skein\internal\reference();
    $mr = load($dir, $dt, project: $ref);
    if ($m->cacheDtype !== $m->dtype) {   // (a GGUF file's caches are Float16: a value one rounding step apart on two backends would be all the difference; the caches in the compute dtype)
        $again = fn(Skein\models\CausalLM $x, Skein\Project $q, array $set) => new ($x::class)($x->weights, $x->config, $x->dtype, (fn() => $this->prefix)->call($x), cacheDtype: $x->dtype, numerics: 'auto', project: $q, settings: $set);
        [$m, $mr] = [$again($m, $p, $settings), $again($mr, $ref, [])];
    }
    [$R, $P, $max] = [4, 5, 32];
    $flat = $m->flatDecoder($max, $R, $P)->withDimensions(['tokens' => 16]);
    $slot = $mr->decoder($max, true, 0, $P);
    $spec = function (Skein\models\CausalLM $x) use ($max, $P) { $s = []; foreach ($x->stateSpec($max) as $n => [$dt, $sh]) { $sh[0] = $P; $s[$n] = [$dt, $sh]; } return $s; };
    [$sf, $ss] = [$m->newState($max, $spec($m), []), $mr->newState($max, $spec($mr), [])];   // (a recipe's pools may be laid out as the class's are not)
    $host = fn($t) => $t->to(Buffers\CpuDevice::get())->toArray();
    $v = $m->vocabSize();
    $seqs = [['slot' => 1, 'toks' => array_map(fn($t) => $t % $v, [5, 17, 3, 42, 8, 99, 1]), 'pos' => 0], ['slot' => 3, 'toks' => array_map(fn($t) => $t % $v, [23, 7, 61]), 'pos' => 0]];
    $worst = 0.0;
    for ($round = 0; $round < 4; $round++) {
        $toks = $tpos = $pos = $sl = $last = []; $st = [0];
        foreach ($seqs as $s) {
            foreach ($s['toks'] as $i => $t) { $toks[] = $t; $tpos[] = $s['pos'] + $i; }
            $pos[] = $s['pos']; $sl[] = $s['slot']; $st[] = count($toks); $last[] = count($toks) - 1;
        }
        for ($r = count($seqs); $r < $R; $r++) { $pos[] = 0; $sl[] = $padSlot ?? $P - 1; $st[] = count($toks); $last[] = 0; }
        $N = count($toks);
        $res = array_combine(array_keys($flat->outputs), $p->compute($flat, array_intersect_key(['tokens' => I($toks, [1, $N]), 'tpos' => I($tpos, [1, $N]), 'positions' => I($pos), 'slots' => I($sl), 'starts' => I($st), 'last' => I($last)], $flat->inputs) + $sf));   // (tpos: only where a layer rotates)
        $lf = $host($res['logits']);
        foreach (array_keys($sf) as $k) $sf[$k] = $res["out.$k"];
        foreach ($seqs as $j => $s) {
            $n = count($s['toks']);
            $r2 = array_combine(array_keys($slot->outputs), $ref->compute($slot, ['tokens' => I($s['toks'], [1, $n]), 'positions' => I([$s['pos']]), 'slots' => I([$s['slot']])] + $ss));
            foreach (array_keys($ss) as $k) $ss[$k] = $r2["out.$k"];
            $ls = $host($r2['logits'])[0];
            foreach ($ls as $v => $x) $worst = max($worst, abs($x - $lf[$j][$v]));
            $seqs[$j]['pos'] += $n;
            $seqs[$j]['toks'] = [array_search(max($ls), $ls)];
        }
    }
    return $worst;
}

/** (compiler 4, item 1+4) a tiny Gemma 3 GGUF at $path: 6 layers (5 local with a sliding window of 4, the sixth global), so a sequence of 7 prompt
 *  tokens and its decode steps read past the window */
function gemma3_tiny(string $path, int $seed = 5): void
{
    mt_srand($seed);
    [$H, $V, $L, $h, $hk, $d, $ff] = [32, 64, 6, 4, 2, 16, 48];
    $rnd = function (array $shape, float $s = 0.15) {
        $v = [];
        for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand(-1000, 1000) / 1000) * $s;
        return Buffers\Buffer::fromString(pack('g*', ...$v))->view(Buffers\DType::Float32, $shape);
    };
    $ones = fn(int $n) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 1.0 + mt_rand(-100, 100) / 1000, range(1, $n))))->view(Buffers\DType::Float32, [$n]);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output_norm.weight' => $ones($H)];
    for ($l = 0; $l < $L; $l++) {
        $t += ["blk.$l.attn_norm.weight" => $ones($H), "blk.$l.attn_q.weight" => $rnd([$h * $d, $H]), "blk.$l.attn_k.weight" => $rnd([$hk * $d, $H]),
            "blk.$l.attn_v.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_output.weight" => $rnd([$H, $h * $d]), "blk.$l.attn_q_norm.weight" => $ones($d),
            "blk.$l.attn_k_norm.weight" => $ones($d), "blk.$l.post_attention_norm.weight" => $ones($H), "blk.$l.ffn_norm.weight" => $ones($H),
            "blk.$l.ffn_gate.weight" => $rnd([$ff, $H]), "blk.$l.ffn_up.weight" => $rnd([$ff, $H]), "blk.$l.ffn_down.weight" => $rnd([$H, $ff]), "blk.$l.post_ffw_norm.weight" => $ones($H)];
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'gemma3', 'gemma3.block_count' => $L, 'gemma3.context_length' => 256, 'gemma3.embedding_length' => $H,
        'gemma3.feed_forward_length' => $ff, 'gemma3.attention.head_count' => $h, 'gemma3.attention.head_count_kv' => $hk, 'gemma3.attention.key_length' => $d,
        'gemma3.attention.value_length' => $d, 'gemma3.attention.sliding_window' => 4, 'gemma3.rope.freq_base' => 1000000.0, 'gemma3.attention.layer_norm_rms_epsilon' => 1e-6,
        'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

/** (compiler 4, item 1+4) a tiny Gemma 4 GGUF at $path: 4 layers (sliding, sliding, global, sliding; window 4), head widths 16 (sliding) and 32
 *  (global), the last layer reading layer 1's keys and values, per-layer embeddings of 8 */
function gemma4_tiny(string $path, int $seed = 6): void
{
    mt_srand($seed);
    [$H, $V, $L, $h, $hk, $ff, $pl] = [32, 64, 4, 4, 2, 48, 8];
    $sliding = [true, true, false, true];
    $rnd = function (array $shape, float $s = 0.15) {
        $v = [];
        for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand(-1000, 1000) / 1000) * $s;
        return Buffers\Buffer::fromString(pack('g*', ...$v))->view(Buffers\DType::Float32, $shape);
    };
    $ones = fn(int $n) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 1.0 + mt_rand(-100, 100) / 1000, range(1, $n))))->view(Buffers\DType::Float32, [$n]);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output_norm.weight' => $ones($H), 'per_layer_token_embd.weight' => $rnd([$V, $L * $pl], 0.5),
        'per_layer_model_proj.weight' => $rnd([$L * $pl, $H]), 'per_layer_proj_norm.weight' => $ones($pl)];
    for ($l = 0; $l < $L; $l++) {
        $d = $sliding[$l] ? 16 : 32;
        $t += ["blk.$l.attn_norm.weight" => $ones($H), "blk.$l.attn_q.weight" => $rnd([$h * $d, $H]), "blk.$l.attn_q_norm.weight" => $ones($d),
            "blk.$l.attn_output.weight" => $rnd([$H, $h * $d]), "blk.$l.post_attention_norm.weight" => $ones($H), "blk.$l.ffn_norm.weight" => $ones($H),
            "blk.$l.ffn_gate.weight" => $rnd([$ff, $H]), "blk.$l.ffn_up.weight" => $rnd([$ff, $H]), "blk.$l.ffn_down.weight" => $rnd([$H, $ff]), "blk.$l.post_ffw_norm.weight" => $ones($H),
            "blk.$l.inp_gate.weight" => $rnd([$pl, $H]), "blk.$l.proj.weight" => $rnd([$H, $pl]), "blk.$l.post_norm.weight" => $ones($H)];
        if ($l < $L - 1) $t += ["blk.$l.attn_k.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_v.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_k_norm.weight" => $ones($d)];
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'gemma4', 'gemma4.block_count' => $L, 'gemma4.context_length' => 256, 'gemma4.embedding_length' => $H,
        'gemma4.feed_forward_length' => array_fill(0, $L, $ff), 'gemma4.attention.head_count' => $h, 'gemma4.attention.head_count_kv' => $hk, 'gemma4.attention.key_length' => 32,
        'gemma4.attention.value_length' => 32, 'gemma4.attention.key_length_swa' => 16, 'gemma4.attention.sliding_window' => 4, 'gemma4.attention.sliding_window_pattern' => $sliding,
        'gemma4.attention.shared_kv_layers' => 1, 'gemma4.embedding_length_per_layer_input' => $pl, 'gemma4.rope.freq_base' => 1000000.0, 'gemma4.rope.freq_base_swa' => 10000.0,
        'gemma4.attention.layer_norm_rms_epsilon' => 1e-6, 'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

/** (compiler 4, item 1+4) a tiny gpt-oss GGUF at $path: 2 layers (the first with a sliding window of 4), a sink logit per head, biases, 4 experts of
 *  which 2 are chosen */
function gptoss_tiny(string $path, int $seed = 7): void
{
    mt_srand($seed);
    [$H, $V, $L, $h, $hk, $d, $E, $ff] = [32, 64, 2, 4, 2, 16, 4, 32];
    $rnd = function (array $shape, float $s = 0.15) {
        $v = [];
        for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand(-1000, 1000) / 1000) * $s;
        return Buffers\Buffer::fromString(pack('g*', ...$v))->view(Buffers\DType::Float32, $shape);
    };
    $ones = fn(int $n) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 1.0 + mt_rand(-100, 100) / 1000, range(1, $n))))->view(Buffers\DType::Float32, [$n]);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output.weight' => $rnd([$V, $H], 0.5), 'output_norm.weight' => $ones($H)];
    for ($l = 0; $l < $L; $l++) {
        $t += ["blk.$l.attn_norm.weight" => $ones($H), "blk.$l.attn_q.weight" => $rnd([$h * $d, $H]), "blk.$l.attn_q.bias" => $rnd([$h * $d]),
            "blk.$l.attn_k.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_k.bias" => $rnd([$hk * $d]), "blk.$l.attn_v.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_v.bias" => $rnd([$hk * $d]),
            "blk.$l.attn_output.weight" => $rnd([$H, $h * $d]), "blk.$l.attn_output.bias" => $rnd([$H]), "blk.$l.attn_sinks.weight" => $rnd([$h], 1.0),
            "blk.$l.post_attention_norm.weight" => $ones($H), "blk.$l.ffn_gate_inp.weight" => $rnd([$E, $H], 0.6), "blk.$l.ffn_gate_inp.bias" => $rnd([$E]),
            "blk.$l.ffn_gate_exps.weight" => $rnd([$E, $ff, $H]), "blk.$l.ffn_gate_exps.bias" => $rnd([$E, $ff]), "blk.$l.ffn_up_exps.weight" => $rnd([$E, $ff, $H]),
            "blk.$l.ffn_up_exps.bias" => $rnd([$E, $ff]), "blk.$l.ffn_down_exps.weight" => $rnd([$E, $H, $ff]), "blk.$l.ffn_down_exps.bias" => $rnd([$E, $H])];
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'gpt-oss', 'gpt-oss.block_count' => $L, 'gpt-oss.context_length' => 256, 'gpt-oss.embedding_length' => $H,
        'gpt-oss.feed_forward_length' => $ff, 'gpt-oss.attention.head_count' => $h, 'gpt-oss.attention.head_count_kv' => $hk, 'gpt-oss.attention.key_length' => $d,
        'gpt-oss.attention.value_length' => $d, 'gpt-oss.attention.sliding_window' => 4, 'gpt-oss.rope.freq_base' => 150000.0, 'gpt-oss.attention.layer_norm_rms_epsilon' => 1e-5,
        'gpt-oss.expert_count' => $E, 'gpt-oss.expert_used_count' => 2, 'gpt-oss.expert_feed_forward_length' => $ff,
        'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

/** (compiler 4, item 1+4) a tiny LFM3 GGUF at $path: 4 layers (short convolution of 3 taps, sliding attention with a window of 4, short convolution,
 *  global attention), hidden 128 (the convolution's channels as ggml-cuda's own kernel takes them) */
function lfm3_tiny(string $path, int $seed = 8, array $kv = [0, 2, 0, 2], int $window = 4): void
{
    mt_srand($seed);
    [$H, $V, $h, $d, $ff] = [128, 64, 4, 16, 64];
    $L = count($kv);
    $rnd = function (array $shape, float $s = 0.1) {
        $v = [];
        for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand(-1000, 1000) / 1000) * $s;
        return Buffers\Buffer::fromString(pack('g*', ...$v))->view(Buffers\DType::Float32, $shape);
    };
    $ones = fn(int $n) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 1.0 + mt_rand(-100, 100) / 1000, range(1, $n))))->view(Buffers\DType::Float32, [$n]);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output_norm.weight' => $ones($H)];
    for ($l = 0; $l < $L; $l++) {
        $t += ["blk.$l.attn_norm.weight" => $ones($H), "blk.$l.post_attention_norm.weight" => $ones($H), "blk.$l.ffn_norm.weight" => $ones($H), "blk.$l.post_ffw_norm.weight" => $ones($H),
            "blk.$l.ffn_gate.weight" => $rnd([$ff, $H]), "blk.$l.ffn_up.weight" => $rnd([$ff, $H]), "blk.$l.ffn_down.weight" => $rnd([$H, $ff])];
        if ($kv[$l]) {
            $hk = $kv[$l];
            $t += ["blk.$l.attn_q.weight" => $rnd([$h * $d, $H]), "blk.$l.attn_k.weight" => $rnd([$hk * $d, $H]), "blk.$l.attn_v.weight" => $rnd([$hk * $d, $H]),
                "blk.$l.attn_q_norm.weight" => $ones($d), "blk.$l.attn_k_norm.weight" => $ones($d), "blk.$l.attn_gate.weight" => $rnd([$h, $H]), "blk.$l.attn_output.weight" => $rnd([$H, $h * $d])];
        } else {
            $t += ["blk.$l.shortconv.in_proj.weight" => $rnd([3 * $H, $H]), "blk.$l.shortconv.conv.weight" => $rnd([$H, 3], 0.5), "blk.$l.shortconv.out_proj.weight" => $rnd([$H, $H])];
        }
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'lfm3', 'lfm3.block_count' => $L, 'lfm3.context_length' => 256, 'lfm3.embedding_length' => $H,
        'lfm3.feed_forward_length' => $ff, 'lfm3.attention.head_count' => $h, 'lfm3.attention.head_count_kv' => $kv, 'lfm3.attention.key_length' => $d,
        'lfm3.attention.value_length' => $d, 'lfm3.attention.sliding_window' => $window, 'lfm3.attention.sliding_window_pattern' => array_map(fn($l) => $l === 1, array_keys($kv)),
        'lfm3.shortconv.l_cache' => 3, 'lfm3.rope.freq_base' => 1000000.0, 'lfm3.attention.layer_norm_rms_epsilon' => 1e-5,
        'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

/** (compiler 4, item 1+4) a tiny Nemotron-H GGUF at $path: 4 layers (Mamba2, attention, a squared-ReLU MLP, Mamba2): the Mamba2 mixers of 4 heads
 *  of 16 in 2 groups, a state of 16, a convolution of 4 taps over 128 channels */
function nemotronh_tiny(string $path, int $seed = 9): void
{
    mt_srand($seed);
    [$H, $V, $h, $hk, $d, $ff] = [32, 64, 4, 2, 16, 48];
    [$inner, $heads, $G, $Ns, $K] = [64, 4, 2, 16, 4];
    $cc = $inner + 2 * $G * $Ns;
    $kv = [0, $hk, 0, 0]; $ffs = [0, 0, $ff, 0];
    $rnd = function (array $shape, float $s = 0.15) {
        $v = [];
        for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand(-1000, 1000) / 1000) * $s;
        return Buffers\Buffer::fromString(pack('g*', ...$v))->view(Buffers\DType::Float32, $shape);
    };
    $ones = fn(int ...$shape) => Buffers\Buffer::fromString(pack('g*', ...array_map(fn() => 1.0 + mt_rand(-100, 100) / 1000, range(1, array_product($shape)))))->view(Buffers\DType::Float32, $shape);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output.weight' => $rnd([$V, $H], 0.5), 'output_norm.weight' => $ones($H)];
    foreach ($kv as $l => $k) {
        $t["blk.$l.attn_norm.weight"] = $ones($H);
        if ($k) {
            $t += ["blk.$l.attn_q.weight" => $rnd([$h * $d, $H]), "blk.$l.attn_k.weight" => $rnd([$k * $d, $H]), "blk.$l.attn_v.weight" => $rnd([$k * $d, $H]), "blk.$l.attn_output.weight" => $rnd([$H, $h * $d])];
        } elseif ($ffs[$l]) {
            $t += ["blk.$l.ffn_up.weight" => $rnd([$ffs[$l], $H]), "blk.$l.ffn_down.weight" => $rnd([$H, $ffs[$l]])];
        } else {
            $t += ["blk.$l.ssm_in.weight" => $rnd([$inner + $cc + $heads, $H]), "blk.$l.ssm_conv1d.weight" => $rnd([$cc, $K], 0.5), "blk.$l.ssm_conv1d.bias" => $rnd([$cc]),
                "blk.$l.ssm_dt.bias" => $rnd([$heads]), "blk.$l.ssm_a" => Buffers\Buffer::fromString(pack('g*', -0.5, -1.0, -1.5, -2.0))->view(Buffers\DType::Float32, [$heads]),
                "blk.$l.ssm_d" => $ones($heads), "blk.$l.ssm_norm.weight" => $ones($G, intdiv($inner, $G)), "blk.$l.ssm_out.weight" => $rnd([$H, $inner])];
        }
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'nemotron_h', 'nemotron_h.block_count' => count($kv), 'nemotron_h.context_length' => 256, 'nemotron_h.embedding_length' => $H,
        'nemotron_h.feed_forward_length' => $ffs, 'nemotron_h.attention.head_count' => $h, 'nemotron_h.attention.head_count_kv' => $kv, 'nemotron_h.attention.key_length' => $d,
        'nemotron_h.attention.value_length' => $d, 'nemotron_h.ssm.conv_kernel' => $K, 'nemotron_h.ssm.inner_size' => $inner, 'nemotron_h.ssm.state_size' => $Ns,
        'nemotron_h.ssm.time_step_rank' => $heads, 'nemotron_h.ssm.group_count' => $G, 'nemotron_h.attention.layer_norm_rms_epsilon' => 1e-5,
        'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

/** (compiler 4, item 1+4) $fns run as fibers (Skein's waiter: Fiber::suspend), each to its end: their results by key */
function flat_fibers(array $fns): array
{
    Skein\setup_async(fn($stream) => Fiber::suspend($stream));
    try {
        $fibers = $streams = $results = [];
        foreach ($fns as $k => $fn) {
            $fibers[$k] = new Fiber($fn);
            $s = $fibers[$k]->start();
            if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); unset($fibers[$k]); } else $streams[$k] = $s;
        }
        while ($fibers) {
            $r = $streams; $w = $e = null;
            if (!stream_select($r, $w, $e, 60)) throw new RuntimeException('timeout');
            foreach ($r as $k => $_) {
                $s = $fibers[$k]->resume();
                if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
            }
        }
        ksort($results);
        return $results;
    } finally {
        Skein\reset_async();
    }
}

/** (compiler 4) the plans of counts a Generator's flat batch has made (its bound plan's, Plan::Bounded) */
function flat_count_plans(Skein\models\Generator $g): int
{
    $n = 0;
    foreach ($g->stats()['flat']['plans'] ?? [] as $p) $n = max($n, (int)($p['backend_info']['run_count_plans'] ?? 0));
    return $n;
}
