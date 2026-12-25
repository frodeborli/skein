<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\gguf;

use Buffers\DType;

/**
 * The tensors of a GGUF file under the names of the Hugging Face checkpoint that the model builders read (model.layers.N.self_attn.q_proj.weight ...), mapped:
 * dense ones (F32, F16, BF16) as read-only Tensors, block-quantised ones (Q4_0, Q4_1, Q5_0, Q8_0, Q4_K) as Skein\Quantized Expressions over their bytes, which
 * converted() dequantises in the graph. config() is the configuration a config.json would give; tokenizer() the tokenizer of the metadata.
 */
final class Weights extends \Skein\safetensors\Weights
{
    public readonly GgufFile $file;
    public readonly string $arch;
    /** the architecture whose builder reads the file: qwen2.5-VL, Qwen3-VL are their text models (M-RoPE with the same position in every section is the rotary embedding), the vision tensors kept under vision.gguf.* */
    public readonly string $family;

    private const DENSE = ['F32' => DType::Float32, 'F16' => DType::Float16, 'BF16' => DType::BFloat16, 'F64' => DType::Float64,
        'I8' => DType::Int8, 'I16' => DType::Int16, 'I32' => DType::Int32, 'I64' => DType::Int64];
    private const QUANT = ['Q4_0' => 'q4_0', 'Q4_1' => 'q4_1', 'Q5_0' => 'q5_0', 'Q8_0' => 'q8_0', 'Q4_K' => 'q4_k', 'Q5_K' => 'q5_k', 'Q6_K' => 'q6_k',
        'Q2_0' => 'q2_0', 'Q1_0' => 'q1_0', 'IQ4_NL' => 'iq4_nl', 'IQ4_XS' => 'iq4_xs', 'IQ3_S' => 'iq3_s', 'MXFP4' => 'mxfp4', 'NVFP4' => 'nvfp4'];
    /** GGUF tensor names (after blk.N.) => Hugging Face names (after model.layers.N.), for the Llama and Qwen2/Qwen3 architectures */
    private const LAYER = [
        'attn_norm' => 'input_layernorm', 'ffn_norm' => 'post_attention_layernorm',
        'attn_q' => 'self_attn.q_proj', 'attn_k' => 'self_attn.k_proj', 'attn_v' => 'self_attn.v_proj', 'attn_output' => 'self_attn.o_proj',
        'attn_q_norm' => 'self_attn.q_norm', 'attn_k_norm' => 'self_attn.k_norm',
        'ffn_gate' => 'mlp.gate_proj', 'ffn_up' => 'mlp.up_proj', 'ffn_down' => 'mlp.down_proj',
    ];
    private const GLOBAL = ['token_embd' => 'model.embed_tokens', 'output_norm' => 'model.norm', 'output' => 'lm_head', 'rope_freqs' => 'model.rope_freqs', 'per_layer_token_embd' => 'model.embed_tokens_per_layer', 'per_layer_model_proj' => 'model.per_layer_model_projection', 'per_layer_proj_norm' => 'model.per_layer_projection_norm', 'output_hc_norm' => 'model.hc_head.norm', 'output_hc_down' => 'model.hc_head.down', 'output_hc_up' => 'model.hc_head.up', 'rope_factors_short' => 'model.rope_factors_short', 'rope_factors_long' => 'model.rope_factors_long'];

    /** (archs round 11) whether the architecture has no mapping here and the file is read under its own tensor names (the $own argument) */
    public readonly bool $own;

    /**
     * @param bool $own (archs round 11) accept an architecture that has no mapping here (a recipe for it reads the file: load()'s `recipe`): its tensors keep their
     *        GGUF names (token_embd.weight, blk.0.attn_q.weight ...) and config() is its metadata as a record, see ownConfig(). Architectures with a mapping are unchanged
     */
    public function __construct(string $path, bool $own = false)
    {
        $this->file = new GgufFile($path);
        $this->arch = (string)($this->file->metadata['general.architecture'] ?? '');
        $this->family = self::ALIAS[$this->arch] ?? $this->arch;
        $this->own = $own && !in_array($this->arch, self::ARCHS, true);
        if (!$this->own && !in_array($this->arch, self::ARCHS, true)) {
            throw new \RuntimeException("$path: the GGUF architecture '{$this->arch}' has no mapping to a model builder here (" . implode(', ', self::ARCHS) . "); a SkeinLang recipe for it loads the file under its own tensor names: Skein\\models\\load(\$path, recipe: ...)");
        }
        $entries = [];
        $blocks = $this->blocks();
        // (archs round 2) a split GGUF (llama-gguf-split: split.count files named -0000k-of-0000n.gguf; the first holds the metadata, every file its own tensors)
        $parts = [$path => $this->file];
        $n = (int)($this->file->metadata['split.count'] ?? 1);
        if ($n > 1) {
            if (!preg_match('/^(.*-)\d{5}(-of-\d{5}\.gguf)$/', $path, $mm)) throw new \RuntimeException("$path: split.count $n, but the file name is not <name>-0000k-of-0000n.gguf");
            for ($k = 1; $k <= $n; $k++) {
                $sib = sprintf('%s%05d%s', $mm[1], $k, $mm[2]);
                if ($sib !== $path) $parts[$sib] = new GgufFile($sib);
            }
        }
        $all = [];
        foreach ($parts as $pp => $gf) foreach ($gf->tensors as $name => $t) {
            if (isset($all[$name])) throw new \RuntimeException("$path: the tensor '$name' is in two of the split files");
            $all[$name] = [$pp, $t];
        }
        foreach ($all as $name => [$pp, $t]) {
            // (round 98) the blocks after the model's (Qwen3.5/3.6 files with the multi-token-prediction block, nextn_predict_layers: its
            // blk.<n>.nextn.*): kept under their GGUF names, read by nothing yet
            $hf = $this->own ? $name : (in_array($this->arch, self::ENCODERS, true) ? $name : null) ?? ($this->arch === 'clip' ? self::visionName($name) : null) ?? self::hfName($name, $this->family, isset($this->file->metadata["{$this->arch}.expert_count"])) ?? (str_starts_with($name, 'v.') || str_starts_with($name, 'mm.') ? "vision.gguf.$name" : null) ?? (preg_match('/^blk\.(\d+)\./', $name, $mm) && (int)$mm[1] >= $blocks ? "mtp.gguf.$name"
                : throw new \RuntimeException("$path: no mapping for the tensor '$name'"));
            $e = ['file' => $pp, 'shape' => $t['shape'], 'offset' => $t['offset'], 'length' => $t['length'], 'dtypeName' => $t['typeName'], 'dtype' => self::DENSE[$t['typeName']] ?? null];
            if (isset(self::QUANT[$t['typeName']])) {
                $e['quant'] = self::QUANT[$t['typeName']];
            } elseif ($e['dtype'] === null) {
                throw new \RuntimeException("$path: '$name' is {$t['typeName']}, a format this package does not read (ledger: " . implode(', ', array_keys(self::QUANT + self::DENSE)) . ")");
            }
            $entries[$hf] = $e;
        }
        parent::__construct($path, $entries);
        $this->hadamard();
    }

    /** @var array{0: array<string, array>, 1: array<string, array>} rotation(): the folded weights' input transforms, and the tables' inverse ones (prism.hadamard) */
    private array $rotations = [[], []];

    public function rotation(string $name, bool $inverse = false): ?array
    {
        return $this->rotations[(int)$inverse][$name] ?? null;
    }

    /**
     * Prism ML's Hadamard-folded weights (prism.hadamard.*, version 1 and 2, as llama.cpp reads them): a weight W_f = W D H stored for W, so W x = W_f (H (D x));
     * the token embedding stores rows H D e (its lookups need D (H z)); version 2 (tied_output) reads the head from the token embedding, its input rotated too.
     * gdn_v_grouped: the out projection of the gated delta rule was folded with its input's value heads grouped by key head ('perm' of rotation()).
     * Refused where the file asks for what this reader does not do (another transform or axis, another inverse table than the token embedding).
     */
    private function hadamard(): void
    {
        $m = $this->file->metadata;
        if (!isset($m['prism.hadamard.version'])) return;
        $p = $this->path;
        $v = (int)$m['prism.hadamard.version'];
        $tied = (bool)($m['prism.hadamard.tied_output'] ?? false);
        $block = (int)($m['prism.hadamard.block_size'] ?? 0);
        if (($v !== 1 && $v !== 2) || ($v === 2) !== $tied) throw new \RuntimeException("$p: prism.hadamard version $v with tied_output " . json_encode($tied) . " (1 without, 2 with)");
        if (($m['prism.hadamard.transform'] ?? '') !== 'normalized-sylvester-walsh-hadamard' || ($m['prism.hadamard.axis'] ?? '') !== 'input-last-dimension')
            throw new \RuntimeException("$p: prism.hadamard transform '" . ($m['prism.hadamard.transform'] ?? '') . "' along '" . ($m['prism.hadamard.axis'] ?? '') . "' (normalized-sylvester-walsh-hadamard along input-last-dimension is read)");
        if ($block < 1 || ($block & ($block - 1))) throw new \RuntimeException("$p: prism.hadamard.block_size $block is not a power of two");
        $mode = $m['prism.hadamard.sign_mode'] ?? '';
        $signs = [];
        if ($mode === 'explicit') {
            $vals = $m['prism.hadamard.sign_values'] ?? [];
            $off = 0;
            foreach ($m['prism.hadamard.sign_widths'] ?? [] as $w) {
                if ($w <= 0 || $w % $block || $off + $w > count($vals)) throw new \RuntimeException("$p: a prism.hadamard sign width of $w");
                $signs[$w] = array_slice($vals, $off, $w);
                $off += $w;
            }
            if (!$signs || $off !== count($vals)) throw new \RuntimeException("$p: prism.hadamard.sign_values do not match the widths");
        } elseif ($mode !== 'identity') {
            throw new \RuntimeException("$p: prism.hadamard.sign_mode '$mode'");
        }
        $one = function (string $g) use ($block, $signs, $p, $mode): array {
            $hf = self::hfName($g, $this->arch) ?? throw new \RuntimeException("$p: prism.hadamard names '$g', a tensor not mapped here");
            $k = $this->shape($hf);
            $k = $k[count($k) - 1];
            if ($k % $block) throw new \RuntimeException("$p: the prism.hadamard block of $block does not divide the $k inputs of '$g'");
            if ($mode === 'explicit' && !isset($signs[$k])) throw new \RuntimeException("$p: prism.hadamard has no signs for the $k inputs of '$g'");
            return [$hf, ['block' => $block, 'signs' => $signs[$k] ?? null]];
        };
        $grouped = !empty($m['prism.hadamard.gdn_v_grouped']);
        foreach ($m['prism.hadamard.weight_names'] ?? [] as $g) {
            if (!$this->has(self::hfName($g, $this->arch) ?? '')) throw new \RuntimeException("$p: prism.hadamard names '$g', not in the file");
            [$hf, $r] = $one($g);
            if ($grouped && str_contains($g, '.ssm_out.')) {   // (gdn_v_grouped) the fold read the out projection's input with its value heads grouped by key head, [nk, rep, hd]; the graph has them tiled, [rep, nk, hd]
                $k = $this->shape($hf)[1];
                $nv = (int)($m["{$this->arch}.ssm.time_step_rank"] ?? 0);
                $nk = (int)($m["{$this->arch}.ssm.group_count"] ?? 0);
                if ($nk <= 0 || $nv <= 0 || $nv % $nk || $k % $nv) throw new \RuntimeException("$p: prism.hadamard.gdn_v_grouped with $nv value heads, $nk key heads and $k inputs of '$g'");
                $r['perm'] = [intdiv($nv, $nk), $nk, intdiv($k, $nv)];   // [rep, nk, hd]
            }
            $this->rotations[0][$hf] = $r;
        }
        foreach ($m['prism.hadamard.inverse_weight_names'] ?? [] as $g) {
            if ($g !== 'token_embd.weight') throw new \RuntimeException("$p: prism.hadamard inverse table '$g' (only the token embedding is read)");
            [$hf, $r] = $one($g);
            $this->rotations[1][$hf] = $r;
            if ($tied) $this->rotations[0][$hf] = $r;   // (the head: the token embedding, its input rotated)
        }
        if ($tied && ($this->has('lm_head.weight') || !$this->rotations[1])) throw new \RuntimeException("$p: prism.hadamard.tied_output with an output weight or without a rotated token embedding");
    }

    /** the embedding encoders (Skein\models\Encoder) read their tensors under the GGUF names */
    private const ENCODERS = ['bert', 'nomic-bert'];
    private const ARCHS = ['llama', 'qwen2', 'qwen3', 'gemma', 'gemma2', 'gemma3', 'gemma4', 'lfm3', 'nemotron_h', 'nemotron_h_moe', 'phi3', 'qwen3moe', 'qwen35', 'qwen35moe', 'qwen4exp', 'bert', 'nomic-bert', 'qwen25vl', 'qwen3vl', 'qwen3vlmoe', 'granitemoe', 'gpt-oss', 'clip'];
    private const ALIAS = ['gpt-oss' => 'gpt_oss', 'nemotron_h_moe' => 'nemotron_h', 'qwen25vl' => 'qwen2', 'qwen3vl' => 'qwen3', 'qwen3vlmoe' => 'qwen3moe'];
    /** per architecture, where its names differ (Gemma: a norm before and after the attention and the MLP) */
    private const GEMMA_LAYER = ['ffn_norm' => 'pre_feedforward_layernorm', 'post_attention_norm' => 'post_attention_layernorm', 'post_ffw_norm' => 'post_feedforward_layernorm'];
    private const LAYER_ARCH = ['gemma3' => self::GEMMA_LAYER, 'gemma2' => self::GEMMA_LAYER,
        'gemma4' => self::GEMMA_LAYER + ['inp_gate' => 'per_layer_input_gate', 'proj' => 'per_layer_projection', 'post_norm' => 'per_layer_post_norm', 'layer_output_scale' => 'layer_scalar'],
        /* LFM3: Gemma-style sandwich norms, a gated attention output (one gate per head), and the short-convolution blocks of the layers without keys and values */
        'lfm3' => self::GEMMA_LAYER + ['attn_gate' => 'self_attn.gate', 'shortconv.conv.weight' => 'shortconv.conv.weight', 'shortconv.in_proj.weight' => 'shortconv.in_proj.weight', 'shortconv.out_proj.weight' => 'shortconv.out_proj.weight'],
        /* Nemotron-H (Mamba2 / attention / MLP blocks, one norm each): the Mamba2 mixer's tensors */
        'nemotron_h' => ['ssm_in' => 'mixer.in_proj', 'ssm_conv1d' => 'mixer.conv1d', 'ssm_dt.bias' => 'mixer.dt_bias', 'ssm_a' => 'mixer.A', 'ssm_d' => 'mixer.D', 'ssm_norm' => 'mixer.norm', 'ssm_out' => 'mixer.out_proj',
            'exp_probs_b' => 'mlp.exp_probs', 'ffn_up_shexp' => 'mlp.shared_experts.up_proj', 'ffn_down_shexp' => 'mlp.shared_experts.down_proj'],
        'phi3' => ['attn_qkv' => 'self_attn.qkv_proj', 'ffn_up' => 'mlp.gate_up_proj'],
        /* gpt-oss: the norm before the experts is named post_attention_norm; one attention sink logit per head */
        'gpt_oss' => ['post_attention_norm' => 'post_attention_layernorm', 'attn_sinks' => 'self_attn.sinks'],
        'qwen3moe' => self::MOE,
        /* Qwen3.5/3.6 (llama.cpp's converter: A as -exp(A_log) in ssm_a, the norms but the gated one as 1 + w, the value heads in tiled order: Qwen3_5's config) */
        'qwen35' => ['post_attention_norm' => 'post_attention_layernorm', 'attn_qkv' => 'linear_attn.in_proj_qkv', 'attn_gate' => 'linear_attn.in_proj_z',
            'ssm_alpha' => 'linear_attn.in_proj_a', 'ssm_beta' => 'linear_attn.in_proj_b', 'ssm_conv1d' => 'linear_attn.conv1d', 'ssm_norm' => 'linear_attn.norm',
            'ssm_out' => 'linear_attn.out_proj', 'ssm_dt.bias' => 'linear_attn.dt_bias', 'ssm_a' => 'linear_attn.A'],   // (Phi-3: the products fused, as in its checkpoints)
        /* Qwen3.5/3.6-MoE (35B-A3B): Qwen3.5's layers with routed experts and a shared expert (its gate one row, held [hidden]) for the MLP */
        'qwen35moe' => self::MOE + ['ffn_gate_shexp' => 'mlp.shared_expert.gate_proj', 'ffn_up_shexp' => 'mlp.shared_expert.up_proj', 'ffn_down_shexp' => 'mlp.shared_expert.down_proj',
            'ffn_gate_inp_shexp' => 'mlp.shared_expert_gate'],
        /* Qwen4 (qwen4exp: 35B-A3B, Flash-Next): Qwen3.5-MoE's layers inside hyper-connections (hc_*: no layer norms), a sigmoid gate in the gated delta rule's norm, a sparse-attention
         * indexer on the full attention layers, and in one layer the n-gram embedding (ple_*). The projections the converter merged (35B-A3B) keep their merged names (Qwen4Exp splits their products); Flash-Next's files hold them apart (hc_*_down and hc_*_inject, attn_qkv and attn_gate, ssm_alpha and ssm_beta) */
        'qwen4exp' => ['attn_qkv_gate' => 'linear_attn.in_proj_qkv_gate', 'ssm_beta_alpha' => 'linear_attn.in_proj_ba',
            'hc_attn_norm' => 'hc_attn.norm', 'hc_attn_down_inject' => 'hc_attn.down_inject', 'hc_attn_down' => 'hc_attn.down', 'hc_attn_inject' => 'hc_attn.inject', 'hc_attn_up' => 'hc_attn.up',
            'hc_ffn_norm' => 'hc_ffn.norm', 'hc_ffn_down_inject' => 'hc_ffn.down_inject', 'hc_ffn_down' => 'hc_ffn.down', 'hc_ffn_inject' => 'hc_ffn.inject', 'hc_ffn_up' => 'hc_ffn.up',
            'indexer.q_proj.weight' => 'self_attn.indexer.q_proj.weight', 'indexer.k_proj.weight' => 'self_attn.indexer.k_proj.weight', 'indexer.q_norm.weight' => 'self_attn.indexer.q_norm.weight', 'indexer.k_norm.weight' => 'self_attn.indexer.k_norm.weight',
            'ple_key' => 'ple.key', 'ple_value' => 'ple.value', 'ple_norm_key' => 'ple.norm_key', 'ple_norm_query' => 'ple.norm_query', 'ple_norm_conv' => 'ple.norm_conv', 'ple_conv1d' => 'ple.conv1d']];
    private const MOE = ['ffn_gate_inp' => 'mlp.gate', 'ffn_gate_exps' => 'mlp.experts.gate_proj', 'ffn_up_exps' => 'mlp.experts.up_proj', 'ffn_down_exps' => 'mlp.experts.down_proj'];

    /**
     * (widen round 1) llama.cpp's mmproj files (architecture clip) of the projector type qwen3vl_merger (Qwen3-VL, Qwen3.5/3.6/3.8): the vision tower
     * under transformers' names (model.visual.*, what QwenVision reads). The two frames of the patch embedding are two tensors there:
     * patch_embed.proj.weight and patch_embed.proj.weight.1.
     */
    private static function visionName(string $g): ?string
    {
        $blk = ['attn_qkv' => 'attn.qkv', 'attn_out' => 'attn.proj', 'ffn_up' => 'mlp.linear_fc1', 'ffn_down' => 'mlp.linear_fc2', 'ln1' => 'norm1', 'ln2' => 'norm2'];
        $glob = ['v.patch_embd.weight' => 'patch_embed.proj.weight', 'v.patch_embd.weight.1' => 'patch_embed.proj.weight.1', 'v.patch_embd.bias' => 'patch_embed.proj.bias',
            'v.position_embd.weight' => 'pos_embed.weight', 'v.post_ln.weight' => 'merger.norm.weight', 'v.post_ln.bias' => 'merger.norm.bias',
            'mm.0.weight' => 'merger.linear_fc1.weight', 'mm.0.bias' => 'merger.linear_fc1.bias', 'mm.2.weight' => 'merger.linear_fc2.weight', 'mm.2.bias' => 'merger.linear_fc2.bias'];
        if (preg_match('/^v\.blk\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$/', $g, $m)) return isset($blk[$m[2]]) ? "model.visual.blocks.{$m[1]}.{$blk[$m[2]]}.{$m[3]}" : null;
        return isset($glob[$g]) ? 'model.visual.' . $glob[$g] : null;
    }

    /** the model's blocks: block_count without the multi-token-prediction blocks counted in it (nextn_predict_layers: Qwen3.5/3.6 files with them) */
    private function blocks(): int
    {
        $m = $this->file->metadata;
        return (int)($m["{$this->arch}.block_count"] ?? 0) - (int)($m["{$this->arch}.nextn_predict_layers"] ?? 0);
    }

    private static function hfName(string $g, string $arch = 'llama', bool $experts = false): ?string
    {
        $map = (self::LAYER_ARCH[$arch] ?? []) + ($experts ? self::MOE : []) + ($arch === 'qwen35moe' || $arch === 'qwen4exp' ? self::LAYER_ARCH['qwen35'] : []) + ($arch === 'qwen4exp' ? self::LAYER_ARCH['qwen35moe'] : []) + self::LAYER;
        if (preg_match('/^blk\.(\d+)\.(.+)$/', $g, $m) && isset($map[$m[2]])) {   // (a whole name: ssm_a, ssm_dt.bias)
            return "model.layers.{$m[1]}." . $map[$m[2]];
        }
        if (preg_match('/^blk\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$/', $g, $m)) {
            return isset($map[$m[2]]) ? "model.layers.{$m[1]}." . $map[$m[2]] . ".{$m[3]}" : null;
        }
        if (preg_match('/^([a-z_]+)\.(weight|bias)$/', $g, $m)) {
            return isset(self::GLOBAL[$m[1]]) ? self::GLOBAL[$m[1]] . ".{$m[2]}" : null;
        }
        return null;
    }

    /**
     * The configuration as config.json says it (the keys the builders read). For the llama architecture the query and key weights are in the order of
     * llama.cpp's rotary embedding of adjacent pairs (convert_hf_to_gguf.py permutes them): rope_interleaved tells the builder to rotate pairs, which is the
     * same attention as the Hugging Face weights with rotate-half.
     */
    public function config(): array
    {
        $m = $this->file->metadata;
        $a = $this->arch;
        if ($this->own) return $this->ownConfig();
        $f = $this->family;
        $hidden = (int)$m["$a.embedding_length"];
        $first = fn($v) => is_array($v) ? (int)max($v) : (int)$v;   // (Gemma 4: per-layer arrays)
        $heads = $first($m["$a.attention.head_count"]);
        return [
            'model_type' => $f,
            'hidden_size' => $hidden,
            'num_hidden_layers' => $this->blocks(),
            'intermediate_size' => $first($m["$a.feed_forward_length"] ?? 0),   // (none in a mixture of experts without a dense MLP: qwen35moe)
            'num_attention_heads' => $heads,
            'num_key_value_heads' => $first($m["$a.attention.head_count_kv"] ?? $heads),
            'head_dim' => (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
            'rms_norm_eps' => (float)($m["$a.attention.layer_norm_rms_epsilon"] ?? 1e-6),
            'rope_theta' => (float)($m["$a.rope.freq_base"] ?? 10000.0),
            'max_position_embeddings' => (int)($m["$a.context_length"] ?? 4096),
            'vocab_size' => (int)($m["$a.vocab_size"] ?? count($m['tokenizer.ggml.tokens'] ?? [])),
            'tie_word_embeddings' => !$this->has('lm_head.weight'),
            'rope_interleaved' => in_array($f, ['llama', 'granitemoe'], true),
            'rope_attn_factor' => (float)($m["$a.rope.scaling.attn_factor"] ?? 1.0),
            'original_max_position_embeddings' => (int)($m["$a.rope.scaling.original_context_length"] ?? ($m["$a.context_length"] ?? 4096)),
        ] + (($m["$a.rope.scaling.type"] ?? 'none') !== 'none' ? [   // (round 100) the scaling as config.json's rope_scaling (rope_freq_factors(): linear; others refused, not ignored)
            'rope_scaling' => ['rope_type' => $m["$a.rope.scaling.type"], 'factor' => (float)($m["$a.rope.scaling.factor"] ?? 1.0)]
                + ($m["$a.rope.scaling.type"] === 'yarn' ? ['beta_fast' => (float)($m["$a.rope.scaling.yarn_beta_fast"] ?? 32.0), 'beta_slow' => (float)($m["$a.rope.scaling.yarn_beta_slow"] ?? 1.0),
                    'original_max_position_embeddings' => (int)($m["$a.rope.scaling.original_context_length"] ?? 4096)] : []),
        ] : []) + ($f === 'gpt_oss' ? [   /* gpt-oss: every other layer (the even ones) a sliding window; one sink logit per head; experts with biases, the router's top-k softmaxed */
            'sliding_window' => (int)($m["$a.attention.sliding_window"] ?? 128), 'sliding_window_pattern' => 2,
        ] : []) + ($f === 'gemma3' ? [   /* llama.cpp's Gemma 3: local layers at base 10,000, every sixth layer global; the norms hold w + 1 */
            'rope_local_base_freq' => 10000.0, 'sliding_window' => (int)($m["$a.attention.sliding_window"] ?? 512), 'sliding_window_pattern' => 6, 'norm_offset' => false,
            'query_pre_attn_scalar' => (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
        ] : []) + ($f === 'gemma' ? [   /* Gemma 1 (archs round 14): Gemma 2's layers without the sandwich norms, the sliding windows and the soft-capping: one norm before each of the attention and the MLP, the head width from the file (256) */
            'norm_offset' => false, 'query_pre_attn_scalar' => (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
        ] : []) + ($f === 'gemma2' ? [   /* Gemma 2: the same layers without the query/key norms; every other layer (the even ones) a sliding window; both scores and logits soft-capped.
            * llama.cpp: the 27B (46 layers) scales the scores by 1 / sqrt(hidden / heads), the others by 1 / sqrt(head_dim) */
            'rope_local_base_freq' => (float)($m["$a.rope.freq_base"] ?? 10000.0), 'sliding_window' => (int)($m["$a.attention.sliding_window"] ?? 4096), 'sliding_window_pattern' => 2, 'norm_offset' => false,
            'query_pre_attn_scalar' => $this->blocks() === 46 ? intdiv($hidden, $heads) : (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
            'attn_logit_softcapping' => (float)($m["$a.attn_logit_softcapping"] ?? 0.0), 'final_logit_softcapping' => (float)($m["$a.final_logit_softcapping"] ?? 0.0),
        ] : []) + ($f === 'gemma4' ? [   /* Gemma 4: per-layer feed-forward widths and sliding-window flags, head dimensions 256 (sliding) and 512, the last layers sharing the KV of earlier ones, per-layer embeddings */
            'layer_ff' => array_map('intval', (array)$m["$a.feed_forward_length"]), 'layer_sliding' => array_map('boolval', (array)$m["$a.attention.sliding_window_pattern"]),
            'head_dim_swa' => (int)($m["$a.attention.key_length_swa"] ?? $m["$a.attention.key_length"]), 'num_kv_shared_layers' => (int)($m["$a.attention.shared_kv_layers"] ?? 0),
            'hidden_size_per_layer_input' => (int)($m["$a.embedding_length_per_layer_input"] ?? 0), 'rope_local_base_freq' => (float)($m["$a.rope.freq_base_swa"] ?? 10000.0),
            'sliding_window' => (int)$m["$a.attention.sliding_window"], 'norm_offset' => false, 'final_logit_softcapping' => (float)($m["$a.final_logit_softcapping"] ?? 0.0),
        ] : []) + ($f === 'lfm3' ? [   /* LFM3: attention in the layers with key/value heads (head_count_kv an array, 0 in a short-convolution layer), a sliding window per the pattern, the global layers' rotary frequencies in rope_freqs */
            'layer_kv_heads' => array_map('intval', (array)$m["$a.attention.head_count_kv"]), 'layer_sliding' => array_map('boolval', (array)$m["$a.attention.sliding_window_pattern"]),
            'sliding_window' => (int)$m["$a.attention.sliding_window"], 'rope_local_base_freq' => (float)($m["$a.rope.freq_base_swa"] ?? 10000.0),
            'conv_L_cache' => (int)$m["$a.shortconv.l_cache"], 'norm_offset' => false,
        ] : []) + ($f === 'nemotron_h' ? [   /* Nemotron-H: per layer a Mamba2 mixer (head_count_kv 0, no feed-forward), attention (head_count_kv > 0) or a feed-forward block; no rotary embeddings */
            'layer_kv_heads' => array_map('intval', (array)$m["$a.attention.head_count_kv"]),
            'layer_ff' => array_map('intval', is_array($m["$a.feed_forward_length"]) ? $m["$a.feed_forward_length"] : array_fill(0, $this->blocks(), $m["$a.feed_forward_length"])),
            'ssm_conv_kernel' => (int)$m["$a.ssm.conv_kernel"], 'ssm_inner' => (int)$m["$a.ssm.inner_size"], 'ssm_state' => (int)$m["$a.ssm.state_size"],
            'ssm_heads' => (int)$m["$a.ssm.time_step_rank"], 'ssm_groups' => (int)$m["$a.ssm.group_count"], 'norm_offset' => false,
            'expert_weights_norm' => (bool)($m["$a.expert_weights_norm"] ?? false), 'expert_weights_scale' => (float)($m["$a.expert_weights_scale"] ?? 1.0),
        ] : []) + (isset($m["$a.expert_count"]) ? [   /* experts: Qwen3-MoE, Qwen3.5-MoE and Mixtral (the llama architecture with expert_count) */
            'num_experts' => (int)$m["$a.expert_count"], 'num_experts_per_tok' => (int)$m["$a.expert_used_count"],
            'moe_intermediate_size' => (int)($m["$a.expert_feed_forward_length"] ?? 0), 'norm_topk_prob' => true,
            'shared_expert_intermediate_size' => (int)($m["$a.expert_shared_feed_forward_length"] ?? 0),
        ] : []) + (in_array($f, ['qwen35', 'qwen35moe', 'qwen4exp'], true) ? [
            'attn_output_gate' => true, 'norm_offset' => false, 'linear_value_order' => 'tiled',
            // (the recurrent layers as the file lists them, or every full_attention_interval-th layer full attention: files without the list)
            'layer_types' => isset($m["$a.attention.recurrent_layers"])
                ? array_slice(array_map(fn($r) => $r ? 'linear_attention' : 'full_attention', $m["$a.attention.recurrent_layers"]), 0, $this->blocks())
                : array_map(fn($l) => ($l + 1) % (int)($m["$a.full_attention_interval"] ?? 4) === 0 ? 'full_attention' : 'linear_attention', range(0, $this->blocks() - 1)),
            'linear_num_key_heads' => (int)$m["$a.ssm.group_count"], 'linear_num_value_heads' => (int)$m["$a.ssm.time_step_rank"],
            'linear_key_head_dim' => (int)$m["$a.ssm.state_size"], 'linear_value_head_dim' => intdiv((int)$m["$a.ssm.inner_size"], (int)$m["$a.ssm.time_step_rank"]),
            'linear_conv_kernel_dim' => (int)$m["$a.ssm.conv_kernel"],
            'partial_rotary_factor' => (int)$m["$a.rope.dimension_count"] / (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
        ] + (isset($m["$a.rope.dimension_sections"]) ? [   // (widen round 1) M-RoPE's sections, interleaved (llama.cpp's IMROPE for these archs): Qwen3_5::mropeDecoder()
            'rope_parameters' => ['mrope_section' => array_slice(array_map('intval', $m["$a.rope.dimension_sections"]), 0, 3), 'mrope_interleaved' => true],
        ] : []) : []) + ($f === 'qwen4exp' ? [   /* the hyper-connections, the indexer and the n-gram embedding of Qwen4 (llama.cpp: qwen4exp) */
            'hc_count' => (int)$m["$a.hyper_connection.count"], 'hc_low_rank' => (int)$m["$a.hyper_connection.low_rank"],
            'indexer_heads' => (int)$m["$a.attention.indexer.head_count"], 'indexer_head_dim' => (int)$m["$a.attention.indexer.key_length"], 'indexer_top_k' => (int)$m["$a.attention.indexer.top_k"],
            'compress_ratios' => array_slice(array_map('intval', (array)$m["$a.attention.compress_ratios"]), 0, $this->blocks()),
            'rope_interleaved' => false,
        ] + (isset($m["$a.ple.layers"]) ? ['ple' => [
            'layers' => array_map('intval', $m["$a.ple.layers"]), 'ngram' => (int)$m["$a.ple.ngram_size"], 'heads_per_ngram' => (int)$m["$a.ple.heads_per_ngram"], 'conv_kernel' => (int)$m["$a.ple.conv_kernel"],
            'multipliers' => array_map('intval', $m["$a.ple.layer_multipliers"]), 'head_offsets' => array_map('intval', $m["$a.ple.head_offsets"]), 'head_vocab_sizes' => array_map('intval', $m["$a.ple.head_vocab_sizes"]),
            'eos_token_id' => (int)$m["$a.ple.eos_token_id"], 'head_dim' => (int)$m["$a.embedding_length_per_layer_input"],
        ]] : []) : []) + ($f === 'granitemoe' ? [   /* Granite: scalers of the embeddings, every block's output, the attention scores and the logits */
            'embedding_multiplier' => (float)($m["$a.embedding_scale"] ?? 1.0), 'residual_multiplier' => (float)($m["$a.residual_scale"] ?? 1.0),
            'attention_multiplier' => (float)$m["$a.attention.scale"], 'logits_scaling' => (float)($m["$a.logit_scale"] ?? 1.0),
        ] : []) + [
            'bos_token_id' => $m['tokenizer.ggml.bos_token_id'] ?? null,
            'eos_token_id' => $m['tokenizer.ggml.eos_token_id'] ?? null,
        ];
    }

    /**
     * (archs round 11) The metadata of a file of an architecture without a mapping as the recipe's cfg: "<arch>.a.b" is cfg.a.b (a record, nested at each dot:
     * cfg.attention.head_count, cfg.rope.freq_base), "general.x" is cfg.general.x, the tokenizer's arrays are left out (tokenizer()); and the keys the host
     * itself reads: model_type (the architecture's name), vocab_size, hidden_size (embedding_length) and num_hidden_layers (block_count)
     */
    private function ownConfig(): array
    {
        $out = [];
        foreach ($this->file->metadata as $k => $v) {
            if (str_starts_with($k, 'tokenizer.')) continue;
            if (str_starts_with($k, $this->arch . '.')) $k = substr($k, strlen($this->arch) + 1);
            $at = &$out;
            $path = explode('.', $k);
            $leaf = array_pop($path);
            foreach ($path as $p) {
                if (isset($at[$p]) && !is_array($at[$p])) continue 2;   // (a value where a record is wanted: the shorter key wins)
                $at = &$at[$p];
            }
            if (!isset($at[$leaf]) || !is_array($at[$leaf])) $at[$leaf] = $v;
            unset($at);
        }
        $m = $this->file->metadata;
        return $out + ['model_type' => $this->arch, 'hidden_size' => (int)($m["{$this->arch}.embedding_length"] ?? 0), 'num_hidden_layers' => (int)($m["{$this->arch}.block_count"] ?? 0),
            'vocab_size' => (int)($m["{$this->arch}.vocab_size"] ?? count($m['tokenizer.ggml.tokens'] ?? []))];
    }

    public function tokenizer(): \Skein\tokenizers\Tokenizer
    {
        return \Skein\tokenizers\Tokenizer::fromGguf($this->file->metadata);
    }
}
