<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use function Skein\models\load;

/**
 * (cleanup 8a, issues #27 and #29) A mixture whose experts are IQ4_XS: the products of the chosen experts read them where they are, the activation
 * quantised as for every block format. CausalLM::act() chose the formats from a list of its own (IQ4_XS was not on it): the activation stayed Float32,
 * and ggml-cuda then gathered and dequantised the chosen experts of every token (Qwen4-35B-A3B: 33 GB of working memory at a chunk of 512 tokens; its
 * 6.4e9 elements, past 2^31, read NaN in the router's top-k after them). Here 512 tokens of a layer of 8 experts of 512 x 2048, all chosen: the gathered
 * copy would be 2^32 elements (16 GiB of Float32).
 */
function moe_iq4(string $path): void
{
    $H = 2048; $ff = 512; $E = 8; $V = 64; $hd = 128;
    /* (the values of a tensor: a random row of 4099 repeated, so that a 16M-element tensor costs no PHP array of its size) */
    $t = function (array $shape, float $s, int $seed): Buffers\Tensor {
        mt_srand($seed);
        $p = [];
        for ($i = 0; $i < 4099; $i++) $p[] = (mt_rand(-1000, 1000) / 1000) * $s;
        $n = (int)array_product($shape);
        return Buffer::fromString(substr(str_repeat(pack('g*', ...$p), intdiv($n, 4099) + 1), 0, 4 * $n))->view(DType::Float32, $shape);
    };
    /* (IQ4_XS blocks of 256 values in 136 bytes, random: d 2^-14 in Float16, 6-bit scales in scales_h and scales_l, 4-bit indices; every pattern is a valid
     * block. Skein\quantize_blocks() makes no IQ4_XS) */
    $iq4 = function (array $shape, int $seed): array {
        mt_srand($seed);
        $blocks = '';
        for ($b = 0; $b < 251; $b++) {
            $blocks .= pack('v', 0x0400) . pack('v', mt_rand(0, 0xFFFF));
            for ($i = 0; $i < 132; $i++) $blocks .= chr(mt_rand(0, 255));
        }
        $n = intdiv((int)array_product($shape), 256) * 136;
        return ['type' => 'IQ4_XS', 'shape' => $shape, 'bytes' => substr(str_repeat($blocks, intdiv($n, strlen($blocks)) + 1), 0, $n)];
    };
    $ones = fn(int $n) => Buffer::fromString(str_repeat(pack('g', 1.0), $n))->view(DType::Float32, [$n]);
    $w = ['token_embd.weight' => $t([$V, $H], 0.5, 1), 'output.weight' => $t([$V, $H], 0.5, 2), 'output_norm.weight' => $ones($H),
        'blk.0.attn_norm.weight' => $ones($H), 'blk.0.ffn_norm.weight' => $ones($H), 'blk.0.attn_q_norm.weight' => $ones($hd), 'blk.0.attn_k_norm.weight' => $ones($hd),
        'blk.0.attn_q.weight' => $t([16 * $hd, $H], 0.02, 3), 'blk.0.attn_k.weight' => $t([4 * $hd, $H], 0.02, 4), 'blk.0.attn_v.weight' => $t([4 * $hd, $H], 0.02, 5),
        'blk.0.attn_output.weight' => $t([$H, 16 * $hd], 0.02, 6), 'blk.0.ffn_gate_inp.weight' => $t([$E, $H], 0.05, 7),
        'blk.0.ffn_gate_exps.weight' => $iq4([$E, $ff, $H], 8), 'blk.0.ffn_up_exps.weight' => $iq4([$E, $ff, $H], 9), 'blk.0.ffn_down_exps.weight' => $iq4([$E, $H, $ff], 10)];
    Skein\gguf\save($w, $path, ['general.architecture' => 'qwen3moe', 'qwen3moe.block_count' => 1, 'qwen3moe.context_length' => 1024, 'qwen3moe.embedding_length' => $H,
        'qwen3moe.attention.head_count' => 16, 'qwen3moe.attention.head_count_kv' => 4, 'qwen3moe.attention.key_length' => $hd, 'qwen3moe.attention.value_length' => $hd,
        'qwen3moe.rope.freq_base' => 10000.0, 'qwen3moe.attention.layer_norm_rms_epsilon' => 1e-6, 'qwen3moe.expert_count' => $E, 'qwen3moe.expert_used_count' => $E,
        'qwen3moe.expert_feed_forward_length' => $ff, 'tokenizer.ggml.tokens' => array_map(fn($i) => "t$i", range(0, $V - 1)), 'general.file_type' => 0]);
}

t('experts in IQ4_XS: a chunk of 512 tokens on ggml-cuda reads the chosen experts where they are (no gathered copy: working memory under 1 GiB), and its logits are finite and those of ggml-cpu', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) return;
    $f = sys_get_temp_dir() . '/moeiq4' . getmypid() . '.gguf';
    moe_iq4($f);
    try {
        $tok = fn(int $T) => Buffer::fromString(pack('q*', ...array_map(fn($i) => ($i * 7 + 3) % 64, range(0, $T - 1))))->view(DType::Int64, [$T]);
        /* the logits of every position, and the placement's stages */
        $run = function (string $dev, int $T, array $num) use ($f, $tok) {
            $p = new Skein\Project(...$num + ['options' => ['devices' => ["ggml:$dev"]]]);
            $g = load($f, DType::Float32, project: $p)->forward($T);
            $out = $p->compute($g, ['tokens' => $tok($T)]);
            return [flat($out['logits'] ?? $out[0]), $p->placement($g, ['tokens' => $tok($T)])['stages']];
        };
        /* (numerics 'auto' under prefer 'speed': 'mixed' on ggml-cuda, the activation's Q8_1 values multiplied by the blocks as they are) */
        [$l, $stages] = $run('ggml-cuda:0', 512, ['numerics' => 'auto', 'prefer' => 'speed']);
        $cuda = array_slice($l, -64);
        $finite = count(array_filter($cuda, fn($v) => is_finite($v))) === count($cuda);
        check($finite, 'the logits on ggml-cuda are finite: ' . json_encode(array_slice($cuda, 0, 4)));
        $working = max(array_map(fn($s) => $s['temporary'], array_filter($stages, fn($s) => str_contains($s['target'], 'ggml-cuda'))));
        check($working < (1 << 30), sprintf('working memory on ggml-cuda %.1f MiB, under 1 GiB (the gathered copy: 16 GiB)', $working / 1048576));
        /* the product's definition (cleanup): ggml-cpu under the numerics 'llama.cpp' and prefer 'accuracy', the activation's Q8_1 values (libskein writes
         * them from the setting: cleanup round 1) by the chosen experts gathered and dequantised (cpu_dot_q8(): no Q8_K re-quantisation under prefer
         * 'accuracy'), of the first 64 tokens (the gathered copy of 512 would be 2^32 elements, refused); a causal model's position 63 is the same
         * there. Under 'auto' ggml-cpu re-quantises to Q8_K and differed by 2.03% of the largest logit */
        [$c] = $run('ggml-cpu:0', 64, ['numerics' => 'llama.cpp', 'prefer' => 'accuracy']);
        $cpu = array_slice($c, 63 * 64, 64);
        $cuda63 = array_slice($l, 63 * 64, 64);
        $scale = max(array_map('abs', $cpu));
        close(array_map(fn($v) => $v / $scale, $cuda63), array_map(fn($v) => $v / $scale, $cpu), 2e-2, 'ggml-cuda against the definition (ggml-cpu, 64 tokens), over the largest logit');
    } finally {
        @unlink($f);
    }
});

t("under the numerics 'exact' the chosen experts of a chunk on ggml-cuda are gathered and dequantised, and the placement's guess counts the gathered copy", function () {
    /* (cleanup) the plugin's units() said "folded" for every such product, whatever the activation; now it asks the lowering's predicate (mul_mat_id_of()),
     * which says "gathered" under 'exact' on ggml-cuda (no Q8_1 activation): 2 GiB a product here (64 tokens x 8 experts of 512 x 2048 in Float32). A guard
     * that the plan counts it: it passes on 1dd32bd0 too, where the guess counted the gather by the placement's own rules all the same */
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) return;
    $f = sys_get_temp_dir() . '/moeiq4x' . getmypid() . '.gguf';
    moe_iq4($f);
    try {
        $T = 64;
        $tokens = Buffer::fromString(pack('q*', ...array_map(fn($i) => ($i * 7 + 3) % 64, range(0, $T - 1))))->view(DType::Int64, [$T]);
        $p = new Skein\Project(options: ['devices' => ['ggml:ggml-cuda:0']]);
        $g = load($f, DType::Float32, 'exact', project: $p)->forward($T);
        $stages = array_filter($p->placement($g, ['tokens' => $tokens])['stages'], fn($s) => str_contains($s['target'], 'ggml-cuda'));
        $guess = max(array_map(fn($s) => $s['temporary_guess'] ?? $s['temporary'], $stages));
        check($guess >= (2 << 30), sprintf("the guess of working memory on ggml-cuda under 'exact' %.1f MiB, at least one gathered copy (2048 MiB)", $guess / 1048576));
    } finally {
        @unlink($f);
    }
});

/* (issue #27, cleanup 5) under the numerics 'exact' ggml-cuda gathers and dequantises the chosen experts of every token: from 256 tokens a run (8 x
 * 256 x 512 x 2048 = 2^31 elements) the ggml plugin refuses the value, as ggml's kernels index with 32 bits. The Generator plans max_batch_tokens
 * below that from the placement (sizing(): a run of its tokens must stay where the one-token run is) instead of halving a prompt's chunk when a run
 * failed; a prompt of 600 tokens then runs in chunks within it. Before cleanup 5 the slot pool's default was the chunk asked, 512, and only the
 * failed run halved it */
t('experts in IQ4_XS under the numerics exact on ggml-cuda: the slot pool\'s max_batch_tokens is planned under the 2^31-element gather (issue #27), and a prompt of 600 tokens runs within it', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) return;
    $f = sys_get_temp_dir() . '/moeiq4x' . getmypid() . '.gguf';
    moe_iq4($f);
    try {
        $m = load($f, DType::Float32, numerics: 'exact', project: new Skein\Project(['ggml-cuda:0'], backend: 'ggml'), slots: 1);
        $g = new Skein\models\Generator($m, 1024, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
        check($g->maxBatchTokens > 0 && $g->maxBatchTokens < 256, "max_batch_tokens {$g->maxBatchTokens}, under 256 (8 x 256 x 512 x 2048 = 2^31 elements gathered)");
        try {
            $tokens = iterator_to_array($g->generate(array_map(fn($i) => ($i * 7 + 3) % 64, range(0, 599)), 2), false);
        } catch (Skein\DoesNotFitException $e) {
            throw new RuntimeException('the prompt did not fit at the planned figures: ' . json_encode($g->memory()['sizing']) . ': ' . $e->getMessage());
        }
        check(count($tokens) === 2 && min($tokens) >= 0 && max($tokens) < 64, 'two tokens of the vocabulary: ' . json_encode($tokens));
    } finally {
        @unlink($f);
    }
});
