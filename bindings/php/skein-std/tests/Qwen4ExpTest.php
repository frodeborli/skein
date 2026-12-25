<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use function Skein\models\load;

/**
 * Qwen4 (llama.cpp's qwen4exp): a tiny model written as a GGUF with the real file's tensor names (random weights from a seed), 4 layers (the 4th full attention), 2
 * hyper-connection streams, the n-gram embedding in layer 1 (a table of 60 rows, 4 heads), experts and a shared expert. The oracle of the real model is llama.cpp
 * (the greedy contract of tools/benchmarks/general/compare.php, STATE.md of the archs2 round); here the properties that make the states right: tokens fed one
 * at a time, in a chunk, and as the batch form give the same logits, and the n-gram rows are what a loop in PHP over the same hash gives.
 */
function q4_tiny(string $path, int $seed = 3): void
{
    mt_srand($seed);
    $H = 32; $hc = 2; $r = 8; $V = 64; $L = 4; $E = 4; $ff = 16; $kd = 8; $hk = 2; $hv = 4; $conv = 2 * $hk * $kd + $hv * $kd;
    $rnd = fn(array $shape, float $s = 0.15) => Tensor::fromArray((function () use ($shape, $s) {
        $mk = function (array $sh) use (&$mk, $s) { if (count($sh) === 1) { $o = []; for ($i = 0; $i < $sh[0]; $i++) $o[] = (mt_rand(-1000, 1000) / 1000) * $s; return $o; } $n = array_shift($sh); $o = []; for ($i = 0; $i < $n; $i++) $o[] = $mk($sh); return $o; };
        return $mk($shape);
    })(), DType::Float32);
    $ones = fn(int $n) => Tensor::fromArray(array_map(fn($i) => 1.0 + mt_rand(-100, 100) / 1000, range(1, $n)), DType::Float32);
    $t = ['token_embd.weight' => $rnd([$V, $H], 0.5), 'output.weight' => $rnd([$V, $H], 0.5), 'output_hc_norm.weight' => $ones($hc * $H), 'output_hc_down.weight' => $rnd([$r, $hc * $H]), 'output_hc_up.weight' => $rnd([$hc * $H, $r]),
        'per_layer_token_embd.weight' => $rnd([60, 8], 0.5)];
    for ($l = 0; $l < $L; $l++) {
        foreach (['attn', 'ffn'] as $x) {
            $t["blk.$l.hc_{$x}_norm.weight"] = $ones($hc * $H);
            $t["blk.$l.hc_{$x}_down_inject.weight"] = $rnd([$r + $hc, $hc * $H]);
            $t["blk.$l.hc_{$x}_up.weight"] = $rnd([$hc * $H, $r]);
        }
        if ($l % 4 !== 3) {
            $t["blk.$l.attn_qkv_gate.weight"] = $rnd([$conv + $hv * $kd, $H]);
            $t["blk.$l.ssm_conv1d.weight"] = $rnd([$conv, 4]);
            $t["blk.$l.ssm_dt.bias"] = $rnd([$hv]);
            $t["blk.$l.ssm_a"] = Tensor::fromArray([-0.5, -1.0, -1.5, -2.0], DType::Float32);
            $t["blk.$l.ssm_beta_alpha.weight"] = $rnd([2 * $hv, $H]);
            $t["blk.$l.ssm_norm.weight"] = $ones($kd);
            $t["blk.$l.ssm_out.weight"] = $rnd([$H, $hv * $kd]);
        } else {
            $t["blk.$l.attn_q.weight"] = $rnd([4 * 16 * 2, $H]);
            $t["blk.$l.attn_k.weight"] = $rnd([2 * 16, $H]);
            $t["blk.$l.attn_v.weight"] = $rnd([2 * 16, $H]);
            $t["blk.$l.attn_output.weight"] = $rnd([$H, 4 * 16]);
            $t["blk.$l.attn_q_norm.weight"] = $ones(16);
            $t["blk.$l.attn_k_norm.weight"] = $ones(16);
            $t["blk.$l.indexer.q_proj.weight"] = $rnd([16, $H]);
            $t["blk.$l.indexer.k_proj.weight"] = $rnd([8, $H]);
            $t["blk.$l.indexer.q_norm.weight"] = $ones(8);
            $t["blk.$l.indexer.k_norm.weight"] = $ones(8);
        }
        if ($l === 1) {
            $t["blk.$l.ple_key.weight"] = $rnd([$hc * $H, $H]);
            $t["blk.$l.ple_value.weight"] = $rnd([$H, $H]);
            foreach (['key', 'query', 'conv'] as $n) $t["blk.$l.ple_norm_$n.weight"] = $ones($hc * $H);
            $t["blk.$l.ple_conv1d.weight"] = $rnd([$hc * $H, 4]);
        }
        $t["blk.$l.ffn_gate_inp.weight"] = $rnd([$E, $H], 0.6);
        foreach (['gate', 'up'] as $n) $t["blk.$l.ffn_{$n}_exps.weight"] = $rnd([$E, $ff, $H]);
        $t["blk.$l.ffn_down_exps.weight"] = $rnd([$E, $H, $ff]);
        $t["blk.$l.ffn_gate_inp_shexp.weight"] = $rnd([$H]);
        foreach (['gate', 'up'] as $n) $t["blk.$l.ffn_{$n}_shexp.weight"] = $rnd([$ff, $H]);
        $t["blk.$l.ffn_down_shexp.weight"] = $rnd([$H, $ff]);
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'qwen4exp', 'qwen4exp.block_count' => $L, 'qwen4exp.context_length' => 256, 'qwen4exp.embedding_length' => $H,
        'qwen4exp.attention.head_count' => 4, 'qwen4exp.attention.head_count_kv' => 2, 'qwen4exp.attention.key_length' => 16, 'qwen4exp.attention.value_length' => 16,
        'qwen4exp.rope.dimension_sections' => [2, 1, 1, 0], 'qwen4exp.rope.freq_base' => 10000.0, 'qwen4exp.rope.dimension_count' => 8, 'qwen4exp.attention.layer_norm_rms_epsilon' => 1e-6,
        'qwen4exp.expert_count' => $E, 'qwen4exp.expert_used_count' => 2, 'qwen4exp.expert_feed_forward_length' => $ff, 'qwen4exp.expert_shared_feed_forward_length' => $ff,
        'qwen4exp.ssm.conv_kernel' => 4, 'qwen4exp.ssm.state_size' => $kd, 'qwen4exp.ssm.group_count' => $hk, 'qwen4exp.ssm.time_step_rank' => $hv, 'qwen4exp.ssm.inner_size' => $hv * $kd,
        'qwen4exp.full_attention_interval' => 4, 'qwen4exp.hyper_connection.count' => $hc, 'qwen4exp.hyper_connection.low_rank' => $r,
        'qwen4exp.attention.indexer.head_count' => 2, 'qwen4exp.attention.indexer.key_length' => 8, 'qwen4exp.attention.indexer.top_k' => 8, 'qwen4exp.attention.compress_ratios' => [0, 0, 0, 4],
        'qwen4exp.ple.layers' => [1], 'qwen4exp.ple.ngram_size' => 3, 'qwen4exp.ple.heads_per_ngram' => 2, 'qwen4exp.ple.conv_kernel' => 4, 'qwen4exp.embedding_length_per_layer_input' => 8,
        'qwen4exp.ple.layer_multipliers' => [1500450271, 1103515245, 805306457], 'qwen4exp.ple.head_offsets' => [0, 11, 24, 41], 'qwen4exp.ple.head_vocab_sizes' => [11, 13, 17, 19], 'qwen4exp.ple.eos_token_id' => 5,
        'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

// (the first case pins the reference backend as the oracle; the n-gram hash is Int64 arithmetic, which ggml cannot do exactly ("mul of integers not proven within
// 2^24"): the second case runs the same model on ggml with its default devices, where libskein's lookup front computes the hash on the host and gathers the rows)
t('qwen4exp: a tiny file loads as Qwen4Exp; one token at a time, one chunk and the batch form give the same logits (reference)', function () {
    $f = sys_get_temp_dir() . '/q4tiny' . getmypid() . '.gguf';
    q4_tiny($f);
    try {
        $m = load($f, DType::Float32, project: P());
        check($m instanceof Skein\models\Qwen4Exp, 'class ' . get_class($m));
        $ids = [7, 5, 12, 12, 33, 5, 5, 9, 40, 12, 7, 7];   // (end-of-text tokens inside: the hash windows are cut)
        $one = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $greedy = [];
        foreach ($ids as $i => $tk) {
            if ($i === count($ids) - 1) $one->step($tk, true); else $greedy[] = $one->step($tk);
        }
        $want = flat($one->logits());
        check(count($want) === 64 && abs(array_sum($want)) > 0, 'logits');
        $chunk = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $chunk->feed(array_slice($ids, 0, 7));   // one chunk, then the rest a token at a time
        foreach (array_slice($ids, 7) as $i => $tk) { if ($i === count($ids) - 8) $chunk->step($tk, true); else $chunk->step($tk); }
        close(flat($chunk->logits()), $want, 1e-4, 'a chunk, then single tokens');
        $m2 = load($f, DType::Float32, project: P(), slots: 2);
        $b = new Skein\models\Generator($m2, 32, ['backend' => 'reference']);
        $bt = [];
        foreach ($b->generate($ids, 3) as $k => $first) { $bt[] = $first; }
        $best = array_keys($want, max($want))[0];
        check($bt[0] === $best, "the batch form's first token {$bt[0]}, the single form's $best");
        $solo = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        check(iterator_to_array($solo->generate($ids, 3), false) === $bt, 'the batch form and the single form generate the same 3 tokens');
    } finally {
        @unlink($f);
    }
});

t('qwen4exp: the n-gram rows are those of the hash in PHP (the end-of-text token cuts the window, the start of a text reads as end-of-text)', function () {
    $f = sys_get_temp_dir() . '/q4tinyh' . getmypid() . '.gguf';
    q4_tiny($f, 5);
    try {
        $w = new Skein\gguf\Weights($f);
        $c = $w->config()['ple'];
        $ids = [7, 5, 12, 12, 33, 5, 5, 9];
        $want = [];
        foreach ($ids as $i => $tk) {
            $ctx = [$tk];
            $cut = false;
            for ($s = 1; $s < $c['ngram']; $s++) {
                $p = $i - $s >= 0 ? $ids[$i - $s] : $c['eos_token_id'];
                $cut = $cut || $p === $c['eos_token_id'];
                $ctx[] = $cut ? $c['eos_token_id'] : $p;
            }
            $row = [];
            for ($g = 2; $g <= $c['ngram']; $g++) {
                $mixed = 0;
                for ($j = 0; $j < $g; $j++) $mixed = $j === 0 ? $ctx[0] * $c['multipliers'][0] : $mixed ^ ($ctx[$j] * $c['multipliers'][$j]);
                for ($h = 0; $h < $c['heads_per_ngram']; $h++) { $k = ($g - 2) * $c['heads_per_ngram'] + $h; $row[] = $mixed % $c['head_vocab_sizes'][$k] + $c['head_offsets'][$k]; }
            }
            $want[] = $row;
        }
        $m = load($f, DType::Float32, project: P());
        $rows = $m->pleRows($ids);   // [T, heads]
        check($rows === $want, 'rows ' . json_encode($rows) . ' want ' . json_encode($want));
    } finally {
        @unlink($f);
    }
});

t('qwen4exp: on ggml with its default devices (the n-gram hash computed by the lookup front, on the host) the logits are the reference backend\'s', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $f = sys_get_temp_dir() . '/q4tinyg' . getmypid() . '.gguf';
    q4_tiny($f, 7);
    try {
        $m = load($f, DType::Float32, project: P());
        $ids = [7, 5, 12, 12, 33, 5, 5, 9, 40, 12, 7, 7];
        $logits = function (array $opts) use ($m, $ids) {
            $g = new Skein\models\Generator($m, 32, $opts);
            $g->feed(array_slice($ids, 0, 7));
            foreach (array_slice($ids, 7) as $i => $tk) { if ($i === count($ids) - 8) $g->step($tk, true); else $g->step($tk); }
            return flat($g->logits());
        };
        $want = $logits(['backend' => 'reference']);
        close($logits([]), $want, 2e-3, 'ggml, default devices');
    } finally {
        @unlink($f);
    }
});

// (issue #27) a mixture's products under the numerics 'exact' multiply a gathered copy of the chosen experts: T * k matrices of ff * hidden elements, which ggml-cuda
// indexes with 32 bits (from 2^31 elements, NaN or an illegal memory access: Qwen4-35B-A3B went wrong from 256 tokens in one run). The model bounds a run's tokens
t('qwen4exp: the model bounds the tokens of a run so that the gathered experts stay below 2^31 elements (issue #27); the Generator keeps within it', function () {
    $f = sys_get_temp_dir() . '/q4tinycap' . getmypid() . '.gguf';
    q4_tiny($f, 4);
    try {
        $m = load($f, DType::Float32, project: P());
        check($m->runTokenCap() === intdiv(2147483647, 2 * 16 * 32), 'cap ' . var_export($m->runTokenCap(), true));   // k = 2 experts of 16 x 32 elements
        check($m->setting('maxBatchTokens') === $m->runTokenCap() && $m->graphSettings()['maxBatchTokens'] === $m->runTokenCap(), 'the model\'s maxBatchTokens is the cap');
        $capped = new class($m->weights, $m->weights->config(), DType::Float32, 'model.') extends Skein\models\Qwen4Exp {
            public function runTokenCap(): ?int { return 5; }
        };
        $ids = [7, 5, 12, 12, 33, 5, 5, 9, 40, 12, 7, 7, 3, 4, 8, 21];
        check($capped->setting('maxBatchTokens') === 5 && $capped->graphSettings()['maxBatchTokens'] === 5, 'cap in the settings');
        $g = new Skein\models\Generator($capped, 32, ['backend' => 'reference']);
        check($g->chunk === 5, 'a prompt chunk of ' . $g->chunk);
        $g->feed(array_slice($ids, 0, -1));
        $g->step(end($ids), true);
        $want = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $want->feed(array_slice($ids, 0, -1));
        $want->step(end($ids), true);
        close(flat($g->logits()), flat($want->logits()), 2e-3, 'chunks of 5 against one chunk');
        $b = new Skein\models\Generator(new class($m->weights, $m->weights->config(), DType::Float32, 'model.', slots: 2) extends Skein\models\Qwen4Exp {
            public function runTokenCap(): ?int { return 5; }
        }, 32, ['backend' => 'reference']);
        check($b->chunk <= 5 && $b->maxBatchTokens <= 5, 'slot pool: chunk ' . $b->chunk . ', run ' . $b->maxBatchTokens);
    } finally {
        @unlink($f);
    }
});

// (issue #28) a sequence that failed (a run whose results were not valid: NaN) leaves what it wrote in its slot; the next sequence in the slot must not see it
t('qwen4exp: a slot of a sequence that failed (NaN in its states) gives the next sequence the logits of a fresh slot (issue #28)', function () {
    $f = sys_get_temp_dir() . '/q4tinyslot' . getmypid() . '.gguf';
    q4_tiny($f, 6);
    try {
        $m = load($f, DType::Float32, project: P(), slots: 1);
        $ids = [7, 5, 12, 12, 33, 5, 5, 9];
        foreach (isset(Skein\backends()['ggml']) ? [['backend' => 'reference'], []] : [['backend' => 'reference']] as $opts) {   // (ggml: its default devices)
        $g = new Skein\models\Generator($m, 32, $opts);
        $fresh = iterator_to_array($g->generate($ids, 4), false);
        $first = $g->generate([3, 4, 8, 21, 9, 9, 14], 6);   // a sequence that is stopped by an error in its second token
        $first->current();
        $pool = (new ReflectionProperty($g, 'state'))->getValue($g);
        foreach ($pool as $t) {   // the states of the failed run: NaN (the floating-point ones)
            if ($t->dtype === DType::Int64) continue;
            Skein\copy_into($t, (new Skein\Full($t->shape->toArray(), NAN, $t->dtype))->compute());
        }
        try { $first->throw(new ValueError('topk(): NaN in what it orders')); check(false, 'the error'); } catch (ValueError) {}
        check(iterator_to_array($g->generate($ids, 4), false) === $fresh, 'the next sequence in the slot: ' . json_encode($fresh) . ' ' . json_encode($opts));
        }
    } finally {
        @unlink($f);
    }
});
