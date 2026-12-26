<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use function Skein\models\load;
require_once __DIR__ . '/flat.inc';

/**
 * Qwen4 (llama.cpp's qwen4exp): a tiny model written as a GGUF with the real file's tensor names (random weights from a seed), 4 layers (the 4th full attention), 2
 * hyper-connection streams, the n-gram embedding in layer 1 (a table of 60 rows, 4 heads), experts and a shared expert. The oracle of the real model is llama.cpp
 * (the greedy contract of tools/benchmarks/general/compare.php, STATE.md of the archs2 round); here the properties that make the states right: tokens fed one
 * at a time, in a chunk, and as the batch form give the same logits, and the n-gram rows are what a loop in PHP over the same hash gives.
 */
function q4_tiny(string $path, int $seed = 3, bool $apart = false, int $topK = 8): void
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
    if ($apart) {   // Flash-Next's files: the products the 35B-A3B converter merged are kept apart (the same weights, split by rows)
        $rows = function (string $name, array $parts) use (&$t) {
            $a = $t[$name]->toArray(); unset($t[$name]);
            $at = 0;
            foreach ($parts as $new => $n) { $t[$new] = Tensor::fromArray(array_slice($a, $at, $n), DType::Float32); $at += $n; }
        };
        for ($l = 0; $l < $L; $l++) {
            foreach (['attn', 'ffn'] as $x) $rows("blk.$l.hc_{$x}_down_inject.weight", ["blk.$l.hc_{$x}_down.weight" => $r, "blk.$l.hc_{$x}_inject.weight" => $hc]);
            if ($l % 4 !== 3) {
                $rows("blk.$l.attn_qkv_gate.weight", ["blk.$l.attn_qkv.weight" => $conv, "blk.$l.attn_gate.weight" => $hv * $kd]);
                $rows("blk.$l.ssm_beta_alpha.weight", ["blk.$l.ssm_beta.weight" => $hv, "blk.$l.ssm_alpha.weight" => $hv]);
            }
        }
    }
    Skein\gguf\save($t, $path, ['general.architecture' => 'qwen4exp', 'qwen4exp.block_count' => $L, 'qwen4exp.context_length' => 256, 'qwen4exp.embedding_length' => $H,
        'qwen4exp.attention.head_count' => 4, 'qwen4exp.attention.head_count_kv' => 2, 'qwen4exp.attention.key_length' => 16, 'qwen4exp.attention.value_length' => 16,
        'qwen4exp.rope.dimension_sections' => [2, 1, 1, 0], 'qwen4exp.rope.freq_base' => 10000.0, 'qwen4exp.rope.dimension_count' => 8, 'qwen4exp.attention.layer_norm_rms_epsilon' => 1e-6,
        'qwen4exp.expert_count' => $E, 'qwen4exp.expert_used_count' => 2, 'qwen4exp.expert_feed_forward_length' => $ff, 'qwen4exp.expert_shared_feed_forward_length' => $ff,
        'qwen4exp.ssm.conv_kernel' => 4, 'qwen4exp.ssm.state_size' => $kd, 'qwen4exp.ssm.group_count' => $hk, 'qwen4exp.ssm.time_step_rank' => $hv, 'qwen4exp.ssm.inner_size' => $hv * $kd,
        'qwen4exp.full_attention_interval' => 4, 'qwen4exp.hyper_connection.count' => $hc, 'qwen4exp.hyper_connection.low_rank' => $r,
        'qwen4exp.attention.indexer.head_count' => 2, 'qwen4exp.attention.indexer.key_length' => 8, 'qwen4exp.attention.indexer.top_k' => $topK, 'qwen4exp.attention.compress_ratios' => [0, 0, 0, 4],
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

/* (cleanup) the Generator's sizing probes its step graph as a placement of its one device; that placement is planned as the one-device compile it
 * stands for: with that compile's lookup front (the token and n-gram tables stay in host memory, the n-gram hash is computed on the host), one
 * stage on the card holding the weights the compiled program holds there. Before, the placer planned the lookups by its own narrower rule (no
 * indices the program computes, no table read through a cast): the hash (integer products and xor, which ggml does not run exactly) had no
 * target on the card, and the sizing widened the probe to the host and the reference backend; Qwen4-35B-A3B's 10.81 GB n-gram table and its
 * 20,480,458,752-element dequantisation went to reference:cpu, and its probe held 21.10 GB on the card where the compiled program holds 21.49 */
t('qwen4exp: placed on its one device (the sizing probe), the step graph is planned as its one-device compile: its lookup front, one stage on the card with the compiled weights (ggml-cuda)', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cuda)\n"; return; }
    $f = sys_get_temp_dir() . '/q4tinyp' . getmypid() . '.gguf';
    q4_tiny($f, 9);
    try {
        $m = load($f, DType::Float32, project: new Skein\Project(), slots: 1);
        $one = $m->decoder(64, true, 0, 1)->withDimensions(['batch' => 1, 'seq' => 4]);
        $i64 = fn(array $v, array $shape) => Buffers\Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape);
        $in = ['positions' => $i64([0], [1]), 'slots' => $i64([0], [1]), 'tokens' => $i64([7, 5, 12, 33], [1, 4])];
        foreach ($m->stateSpec(64) as $k => [$dt, $sh]) { $sh[0] = 1; $in[$k] = (new Buffers\Buffer(max(1, (int)array_product($sh)) * $dt->byteSize()))->view($dt, $sh); }
        $set = ['numerics' => $m->numerics] + $m->graphSettings();
        $pc = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   // (the compiled program: the Generator's step graph on its device)
        $pc->add($one, ...$set);
        $pc->compute($one, $in);
        $w = 0;
        foreach ($pc->memory()['graphs'] as $g) $w += $g['memory']['ggml:ggml-cuda:0']['weights'] ?? 0;
        $tables = [];
        foreach ($pc->stats($one)['plans'] as $pl) foreach ($pl['lookups'] ?? [] as $lk) $tables[] = $lk['bytes'];
        check(count($tables) === 2, 'the compiled program looks the token and the n-gram tables up on the host (' . count($tables) . ' tables)');
        $pp = new Skein\Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);   // (the sizing's probe: a placement of that device)
        $pp->add($one, ...$set);
        $st = $pp->placement($one, $in)['stages'];
        check(count($st) === 1 && $st[0]['target'] === 'ggml:ggml-cuda:0', 'the probe is one stage on the card (' . implode(', ', array_column($st, 'target')) . ')');
        $pw = (int)($st[0]['weights'] ?? -1);
        // (the report's weights are the device's: the lookup tables stay in host memory; the plans' own count of what they uploaded is the figure to meet)
        $up = 0;
        foreach ($pc->stats($one)['plans'] as $pl) $up += (int)($pl['backend_info']['weights_uploaded'] ?? 0);
        check($up > 0 && abs($pw - $up) <= 4096, "its weights are what the compiled plan uploaded, within 4 KB: $pw against $up bytes");
        check(abs($pw - $w) < min($tables ?: [0]), "its weights are the compiled program's, the tables off the card: $pw against $w bytes (the smaller table " . min($tables ?: [0]) . ')');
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

t('qwen4exp: Flash-Next\'s file layout (hc down and inject, attn_qkv and attn_gate, ssm_beta and ssm_alpha as tensors of their own) gives the logits of the merged layout of the same weights', function () {
    $a = sys_get_temp_dir() . '/q4tinya' . getmypid() . '.gguf';
    $b = sys_get_temp_dir() . '/q4tinyb' . getmypid() . '.gguf';
    q4_tiny($a, 11);
    q4_tiny($b, 11, true);
    try {
        $ids = [7, 5, 12, 12, 33, 5, 9, 40];
        $logits = function (string $f) use ($ids) {
            $g = new Skein\models\Generator(load($f, DType::Float32, project: P()), 32, ['backend' => 'reference']);
            $g->feed(array_slice($ids, 0, 5));
            foreach (array_slice($ids, 5) as $i => $tk) { if ($i === count($ids) - 6) $g->step($tk, true); else $g->step($tk); }
            return flat($g->logits());
        };
        close($logits($b), $logits($a), 1e-5, 'apart against merged');
    } finally {
        @unlink($a); @unlink($b);
    }
});

// the indexer (tiny: ratio 4, top_k 8 = 2 blocks; the selection only exists when the generator's maxLen is above top_k)
t('qwen4exp: the indexer selecting every block is dense attention; with fewer blocks selected it is not, and a chunk and single tokens agree (reference)', function () {
    $sparse = sys_get_temp_dir() . '/q4idxs' . getmypid() . '.gguf';
    $dense = sys_get_temp_dir() . '/q4idxd' . getmypid() . '.gguf';
    q4_tiny($sparse, 13);
    q4_tiny($dense, 13, false, 64);   // (the same weights, top_k above the generator's maxLen: no indexer)
    try {
        $logits = function (string $f, array $ids, int $split, int $maxLen = 32) {
            $g = new Skein\models\Generator(load($f, DType::Float32, project: P()), $maxLen, ['backend' => 'reference']);
            if ($split) $g->feed(array_slice($ids, 0, $split));
            foreach (array_slice($ids, $split) as $i => $tk) { if ($i === count($ids) - $split - 1) $g->step($tk, true); else $g->step($tk); }
            return flat($g->logits());
        };
        $ids8 = [7, 5, 12, 12, 33, 5, 9, 40];   // (2 complete blocks at the last token: all are selected)
        close($logits($sparse, $ids8, 0), $logits($dense, $ids8, 0), 1e-4, 'every block selected: the dense logits');
        $ids = [7, 5, 12, 12, 33, 5, 9, 40, 3, 17, 22, 30, 41, 2, 58, 9, 12, 45, 6, 21, 33, 8, 14];   // (5 complete blocks at the last token, 2 selected, 3 cells of the tail)
        $one = $logits($sparse, $ids, 0);
        $d = 0.0;
        foreach (array_map(null, $one, $logits($dense, $ids, 0)) as [$a, $b]) $d = max($d, abs($a - $b));
        check($d > 1e-3, "the selection changes the logits (max difference $d)");
        close($logits($sparse, $ids, 13), $one, 1e-4, 'a chunk of 13 tokens then single tokens');
        close($logits($sparse, $ids, 20), $one, 1e-4, 'a chunk of 20 tokens then single tokens');
    } finally {
        @unlink($sparse); @unlink($dense);
    }
});

t('qwen4exp: the indexer\'s selection on ggml with its default devices gives the reference backend\'s logits', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $f = sys_get_temp_dir() . '/q4idxg' . getmypid() . '.gguf';
    q4_tiny($f, 13);
    try {
        $m = load($f, DType::Float32, project: P());
        $ids = [7, 5, 12, 12, 33, 5, 9, 40, 3, 17, 22, 30, 41, 2, 58, 9, 12, 45, 6, 21, 33, 8, 14];
        $logits = function (array $opts) use ($m, $ids) {
            $g = new Skein\models\Generator($m, 32, $opts);
            $g->feed(array_slice($ids, 0, 13));
            foreach (array_slice($ids, 13) as $i => $tk) { if ($i === count($ids) - 14) $g->step($tk, true); else $g->step($tk); }
            return flat($g->logits());
        };
        close($logits([]), $logits(['backend' => 'reference']), 2e-3, 'ggml, default devices');
    } finally {
        @unlink($f);
    }
});

/* (cleanup 9) the sizing's probe asks for the outputs the compiled program is made for (the pools in place, the next token, the logits): asked for the
 * pools alone, the final layer's mixture, the final norm and lm_head had no consumer and the probe's weights were short of what the compile uploads
 * (Qwen4-35B-A3B: 766 MiB, and no memory for the graph's values at the compile at load) */
t('qwen4exp: the sizing\'s probe asks for the outputs the program is compiled for: its weights include the final layer, the norm and lm_head (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $f = sys_get_temp_dir() . '/q4tinyw' . getmypid() . '.gguf';
    q4_tiny($f, 9);
    try {
        $m = load($f, DType::Float32, project: new Skein\Project(), slots: 2);
        $g = new Skein\models\Generator($m, 64, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prewarm' => false]);
        $weights = function (bool $all) use ($g, $m) {
            return (function () use ($all, $m) {
                $one = $m->decoder($this->cacheLen, true, 0, 1)->withDimensions(['batch' => 1, 'seq' => 1]);
                $p = new Skein\Project(backend: 'ggml', options: ['devices' => ['ggml:ggml-cpu:0']]);
                $p->add($one, ...['numerics' => $m->numerics] + $m->graphSettings());
                $in = $this->slotPlanInputs(1);
                $into = $this->slotPlanInto($in);
                if (!$all) $into = array_filter($into, fn($k) => str_starts_with($k, 'out.'), ARRAY_FILTER_USE_KEY);   // (the pools alone: what the probe asked before)
                $w = 0;
                foreach ($p->placement($one, $in, $into)['stages'] as $st) $w += $st['weights'];
                return $w;
            })->call($g);
        };
        $pools = $weights(false); $all = $weights(true);
        check($all > $pools, "asked for the logits too, the program has the final layer's weights: $all against $pools bytes (the pools alone)");
    } finally {
        @unlink($f);
    }
});

foreach (['reference', 'ggml'] as $backend) {   // (ggml: its default devices, the n-gram hash on the host as in the test above)
    t("qwen4exp (compiler 4, item 1+4): the flat decoder (the n-gram history and its convolution read in each token's own sequence) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/q4flat' . getmypid() . '.gguf';
        q4_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml');
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
}
