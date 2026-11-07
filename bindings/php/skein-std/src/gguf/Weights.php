<?php
namespace Skein\gguf;

use Buffers\DType;

/**
 * The tensors of a GGUF file under the names of the Hugging Face checkpoint that the model builders read (model.layers.N.self_attn.q_proj.weight ...), mapped:
 * dense ones (F32, F16, BF16) as read-only Tensors, block-quantised ones (Q4_0, Q4_1, Q5_0, Q8_0, Q4_K) as Skein\quantized() Expressions over their bytes, which
 * converted() dequantises in the graph. config() is the configuration a config.json would give; tokenizer() the tokenizer of the metadata.
 */
final class Weights extends \Skein\safetensors\Weights
{
    public readonly GgufFile $file;
    public readonly string $arch;

    private const DENSE = ['F32' => DType::Float32, 'F16' => DType::Float16, 'BF16' => DType::BFloat16, 'F64' => DType::Float64,
        'I8' => DType::Int8, 'I16' => DType::Int16, 'I32' => DType::Int32, 'I64' => DType::Int64];
    private const QUANT = ['Q4_0' => 'q4_0', 'Q4_1' => 'q4_1', 'Q5_0' => 'q5_0', 'Q8_0' => 'q8_0', 'Q4_K' => 'q4_k', 'Q5_K' => 'q5_k', 'Q6_K' => 'q6_k'];
    /** GGUF tensor names (after blk.N.) => Hugging Face names (after model.layers.N.), for the Llama and Qwen2/Qwen3 architectures */
    private const LAYER = [
        'attn_norm' => 'input_layernorm', 'ffn_norm' => 'post_attention_layernorm',
        'attn_q' => 'self_attn.q_proj', 'attn_k' => 'self_attn.k_proj', 'attn_v' => 'self_attn.v_proj', 'attn_output' => 'self_attn.o_proj',
        'attn_q_norm' => 'self_attn.q_norm', 'attn_k_norm' => 'self_attn.k_norm',
        'ffn_gate' => 'mlp.gate_proj', 'ffn_up' => 'mlp.up_proj', 'ffn_down' => 'mlp.down_proj',
    ];
    private const GLOBAL = ['token_embd' => 'model.embed_tokens', 'output_norm' => 'model.norm', 'output' => 'lm_head', 'rope_freqs' => 'model.rope_freqs'];

    public function __construct(string $path)
    {
        $this->file = new GgufFile($path);
        $this->arch = (string)($this->file->metadata['general.architecture'] ?? '');
        if (!in_array($this->arch, ['llama', 'qwen2', 'qwen3'], true)) {
            throw new \RuntimeException("$path: the GGUF architecture '{$this->arch}' has no mapping to a model builder here (llama, qwen2, qwen3)");
        }
        $entries = [];
        foreach ($this->file->tensors as $name => $t) {
            $hf = self::hfName($name) ?? throw new \RuntimeException("$path: no mapping for the tensor '$name'");
            $e = ['file' => $path, 'shape' => $t['shape'], 'offset' => $t['offset'], 'length' => $t['length'], 'dtypeName' => $t['typeName'], 'dtype' => self::DENSE[$t['typeName']] ?? null];
            if (isset(self::QUANT[$t['typeName']])) {
                $e['quant'] = self::QUANT[$t['typeName']];
            } elseif ($e['dtype'] === null) {
                throw new \RuntimeException("$path: '$name' is {$t['typeName']}, a format this package does not read (ledger: Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, F32, F16, BF16)");
            }
            $entries[$hf] = $e;
        }
        parent::__construct($path, $entries);
    }

    private static function hfName(string $g): ?string
    {
        if (preg_match('/^blk\.(\d+)\.([a-z_]+)\.(weight|bias)$/', $g, $m)) {
            return isset(self::LAYER[$m[2]]) ? "model.layers.{$m[1]}." . self::LAYER[$m[2]] . ".{$m[3]}" : null;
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
        $hidden = (int)$m["$a.embedding_length"];
        $heads = (int)$m["$a.attention.head_count"];
        return [
            'model_type' => $a,
            'hidden_size' => $hidden,
            'num_hidden_layers' => (int)$m["$a.block_count"],
            'intermediate_size' => (int)$m["$a.feed_forward_length"],
            'num_attention_heads' => $heads,
            'num_key_value_heads' => (int)($m["$a.attention.head_count_kv"] ?? $heads),
            'head_dim' => (int)($m["$a.attention.key_length"] ?? intdiv($hidden, $heads)),
            'rms_norm_eps' => (float)($m["$a.attention.layer_norm_rms_epsilon"] ?? 1e-6),
            'rope_theta' => (float)($m["$a.rope.freq_base"] ?? 10000.0),
            'max_position_embeddings' => (int)($m["$a.context_length"] ?? 4096),
            'vocab_size' => (int)($m["$a.vocab_size"] ?? count($m['tokenizer.ggml.tokens'] ?? [])),
            'tie_word_embeddings' => !$this->has('lm_head.weight'),
            'rope_interleaved' => $a === 'llama',
            'bos_token_id' => $m['tokenizer.ggml.bos_token_id'] ?? null,
            'eos_token_id' => $m['tokenizer.ggml.eos_token_id'] ?? null,
        ];
    }

    public function tokenizer(): \Skein\tokenizers\Tokenizer
    {
        return \Skein\tokenizers\Tokenizer::fromGguf($this->file->metadata);
    }
}
