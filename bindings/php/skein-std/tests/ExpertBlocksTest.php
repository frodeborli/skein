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
        $T = 512;
        $tokens = Buffer::fromString(pack('q*', ...array_map(fn($i) => ($i * 7 + 3) % 64, range(0, $T - 1))))->view(DType::Int64, [$T]);
        $last = function (string $dev) use ($f, $tokens, $T) {
            $p = new Skein\Project(options: ['devices' => ["ggml:$dev"]]);   // (prefer 'speed': numerics 'auto' quantise the activations there)
            $g = load($f, DType::Float32, project: $p)->forward($T);
            $out = $p->compute($g, ['tokens' => $tokens]);
            $l = flat($out['logits'] ?? $out[0]);
            return [array_slice($l, -64), $p->placement($g, ['tokens' => $tokens])['stages']];
        };
        [$cuda, $stages] = $last('ggml-cuda:0');
        $finite = count(array_filter($cuda, fn($v) => is_finite($v))) === count($cuda);
        check($finite, 'the logits on ggml-cuda are finite: ' . json_encode(array_slice($cuda, 0, 4)));
        $working = max(array_map(fn($s) => $s['temporary'], array_filter($stages, fn($s) => str_contains($s['target'], 'ggml-cuda'))));
        check($working < (1 << 30), sprintf('working memory on ggml-cuda %.1f MiB, under 1 GiB (the gathered copy: 16 GiB)', $working / 1048576));
        [$cpu] = $last('ggml-cpu:0');
        /* (to 2% of the largest logit: ggml-cpu quantises the Q8_1 activation's values again to Q8_K for IQ4_XS, ggml-cuda multiplies them as they are;
         * logits of about 20 differed by up to 0.17) */
        $scale = max(array_map('abs', $cpu));
        close(array_map(fn($v) => $v / $scale, $cuda), array_map(fn($v) => $v / $scale, $cpu), 2e-2, 'ggml-cuda against ggml-cpu, over the largest logit');
    } finally {
        @unlink($f);
    }
});
