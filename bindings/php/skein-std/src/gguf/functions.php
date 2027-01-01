<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\gguf;

use Buffers\{DType, Tensor};
use Skein\safetensors\Weights as SafetensorsWeights;
use Skein\{Cast, Contiguous, Permute, Reshape};

/**
 * Writes a GGUF file (version 3, llama.cpp's format). $metadata: key => value, typed as llama.cpp's converter types them: int UINT32 (INT64 if
 * negative or too large), float FLOAT32, bool, string, and lists of strings, ints (INT32) or floats (FLOAT32). $tensors: name => a dense host-
 * computable Tensor (Float32, Float16, BFloat16: F32, F16, BF16), or ['type' => 'Q8_0' | 'Q4_K' | ..., 'shape' => the logical shape, 'bytes' =>
 * the blocks (string) or a function that returns them]. A tensor's data is made only when it is written, one after another.
 */
function save(array $tensors, string $path, array $metadata = []): void
{
    $types = array_flip(array_map(fn($t) => $t[0], GgufFile::TYPES));
    $dense = ['Float32' => 'F32', 'Float16' => 'F16', 'BFloat16' => 'BF16', 'Float64' => 'F64', 'Int8' => 'I8', 'Int16' => 'I16', 'Int32' => 'I32', 'Int64' => 'I64'];
    $str = fn(string $s) => pack('P', strlen($s)) . $s;
    $scalar = function (mixed $v) use ($str): array {
        return match (true) {
            is_bool($v) => [7, $v ? "\1" : "\0"],
            is_int($v) => $v >= 0 && $v <= 0xFFFFFFFF ? [4, pack('V', $v)] : [11, pack('q', $v)],
            is_float($v) => [6, pack('g', $v)],
            is_string($v) => [8, $str($v)],
            default => throw new \InvalidArgumentException('gguf\save(): a metadata value of type ' . get_debug_type($v)),
        };
    };
    $kv = '';
    foreach ($metadata as $k => $v) {
        if (is_array($v)) {
            $v = array_values($v);
            [$t, $enc] = match (true) {
                $v === [] || is_string($v[0]) => [8, $str],
                is_int($v[0]) => [5, fn($x) => pack('l', $x)],
                is_float($v[0]) => [6, fn($x) => pack('g', $x)],
                is_bool($v[0]) => [7, fn($x) => $x ? "\1" : "\0"],
                default => throw new \InvalidArgumentException("gguf\\save(): the list '$k'"),
            };
            $body = $t === 5 ? pack('l*', ...$v) : ($t === 6 ? pack('g*', ...$v) : implode('', array_map($enc, $v)));
            $kv .= $str((string)$k) . pack('V', 9) . pack('V', $t) . pack('P', count($v)) . $body;
        } else {
            [$t, $b] = $scalar($v);
            $kv .= $str((string)$k) . pack('V', $t) . $b;
        }
    }
    /* the directory: per tensor its type, shape and offset in the data (each aligned to 32) */
    $info = '';
    $offset = 0;
    $plan = [];
    foreach ($tensors as $name => $t) {
        if ($t instanceof Tensor) {
            $tn = $dense[$t->dtype->name] ?? throw new \InvalidArgumentException("gguf\\save(): '$name' has the dtype {$t->dtype->name}");
            $shape = $t->shape->toArray();
        } else {
            [$tn, $shape] = [$t['type'], $t['shape']];
        }
        $type = $types[$tn] ?? throw new \InvalidArgumentException("gguf\\save(): '$name' has the type $tn");
        [, $be, $bb] = GgufFile::TYPES[$type];
        $n = (int)array_product($shape);
        if ($n % $be) throw new \InvalidArgumentException("gguf\\save(): '$name' is not a whole number of $tn blocks");
        $bytes = intdiv($n, $be) * $bb;
        $info .= $str((string)$name) . pack('V', count($shape)) . pack('P*', ...array_reverse($shape)) . pack('V', $type) . pack('P', $offset);
        $plan[] = [$name, $t, $bytes];
        $offset += $bytes + (32 - $bytes % 32) % 32;
    }
    $head = 'GGUF' . pack('V', 3) . pack('P', count($tensors)) . pack('P', count($metadata)) . $kv . $info;
    $head .= str_repeat("\0", (32 - strlen($head) % 32) % 32);
    $tmp = "$path.tmp";
    $fh = fopen($tmp, 'wb') ?: throw new \RuntimeException("Cannot write $tmp");
    try {
        fwrite($fh, $head);
        foreach ($plan as [$name, $t, $bytes]) {
            $data = $t instanceof Tensor ? (new Contiguous($t))->compute()->to(\Buffers\CpuDevice::get())->buffer->toString() : (is_string($t['bytes']) ? $t['bytes'] : ($t['bytes'])());
            if (strlen($data) !== $bytes) throw new \LogicException("gguf\\save(): '$name' has " . strlen($data) . " bytes, not $bytes");
            fwrite($fh, $data . str_repeat("\0", (32 - $bytes % 32) % 32));
            unset($data);
        }
    } finally {
        fclose($fh);
    }
    rename($tmp, $path);
}

/**
 * A model as a GGUF file that llama.cpp loads, as convert_hf_to_gguf.py writes it: the architecture's metadata, the tokenizer (byte-level BPE), the
 * tensors under llama.cpp's names and the weights in $type: 'f32', 'f16', 'bf16' (as the converter), 'q8_0' or 'q4_k' (every matrix, as
 * llama-quantize --pure from the Float32 values, bit for bit: Skein\quantize_blocks(); with its fallback: Q4_K's rows that are not whole
 * 256-blocks Q5_0). Vectors (norms, biases) stay F32. $weights: Hugging Face
 * names (a model directory, or a trained or merged model: Weights::withTensors()); $dir: its config.json and tokenizer files.
 *
 * Architectures (config.json's model_type): llama (Llama 2 and 3, SmolLM2, Mistral without sliding windows: the query and key weights permuted to
 * llama.cpp's rotary layout, Llama 3's rope_freqs), qwen2 (Qwen2, Qwen2.5: q/k/v biases), qwen3 (q_norm, k_norm). Others need their names and keys
 * (Gemma 3: norms stored as w + 1, sliding-window keys; Phi-3: the fused products): not written.
 */
function export(SafetensorsWeights $weights, string $dir, string $path, string $type = 'bf16', ?string $name = null): void
{
    $c = \Skein\models\internal\config($dir);
    $a = (string)($c['model_type'] ?? '');
    if (!in_array($a, ['llama', 'qwen2', 'qwen3'], true)) throw new \InvalidArgumentException("gguf\\export(): $dir is a '$a' model (written: llama, qwen2, qwen3)");
    $type = strtolower($type);
    $fileType = ['f32' => 0, 'f16' => 1, 'q8_0' => 7, 'q4_k' => 14, 'bf16' => 32][$type] ?? throw new \InvalidArgumentException("gguf\\export(): no type '$type'");
    $heads = (int)$c['num_attention_heads'];
    $kvHeads = (int)($c['num_key_value_heads'] ?? $heads);
    $hidden = (int)$c['hidden_size'];
    $hd = (int)($c['head_dim'] ?? intdiv($hidden, $heads));
    $meta = [
        'general.architecture' => $a, 'general.type' => 'model', 'general.name' => $name ?? basename(rtrim($dir, '/')),
        "$a.block_count" => (int)$c['num_hidden_layers'], "$a.context_length" => (int)($c['max_position_embeddings'] ?? 4096),
        "$a.embedding_length" => $hidden, "$a.feed_forward_length" => (int)$c['intermediate_size'],
        "$a.attention.head_count" => $heads, "$a.attention.head_count_kv" => $kvHeads,
        "$a.rope.freq_base" => (float)($c['rope_theta'] ?? $c['rope_parameters']['rope_theta'] ?? 10000.0), "$a.attention.layer_norm_rms_epsilon" => (float)($c['rms_norm_eps'] ?? 1e-6),
    ] + (isset($c['head_dim']) ? ["$a.attention.key_length" => $hd, "$a.attention.value_length" => $hd] : []) + [
        'general.file_type' => $fileType,
    ] + ($a === 'llama' ? ["$a.vocab_size" => (int)$c['vocab_size'], "$a.rope.dimension_count" => $hd] : []) + [
        'general.quantization_version' => 2,
    ] + (is_file("$dir/tokenizer.json") ? tokenizer_metadata($dir, (int)$c['vocab_size']) : []);   /* (no tokenizer.json: none; llama.cpp needs one, Skein does not) */
    $rs = $c['rope_scaling'] ?? null;
    if ($rs && ($rs['rope_type'] ?? $rs['type'] ?? '') === 'linear') $meta += ["$a.rope.scaling.type" => 'linear', "$a.rope.scaling.factor" => (float)$rs['factor']];

    $tensors = [];
    if ($a === 'llama' && $rs && ($rs['rope_type'] ?? '') === 'llama3') $tensors['rope_freqs.weight'] = llama3_rope_freqs($hd, (float)$c['rope_theta'], $rs);
    $names = array_flip(HF_NAMES);
    foreach ($weights->names() as $hf) {
        if ($hf === 'lm_head.weight' && ($c['tie_word_embeddings'] ?? false)) continue;   /* (tied: the head is token_embd, as convert_hf_to_gguf.py writes it; the file's lm_head.weight, not read, would be a second head in llama.cpp) */
        if (preg_match('/^model\.layers\.(\d+)\.(.+)\.(weight|bias)$/', $hf, $m)) {
            $g = isset($names[$m[2]]) ? "blk.{$m[1]}.{$names[$m[2]]}.{$m[3]}" : null;
        } else {
            $g = ['model.embed_tokens.weight' => 'token_embd.weight', 'model.norm.weight' => 'output_norm.weight', 'lm_head.weight' => 'output.weight'][$hf] ?? null;
        }
        if ($g === null) throw new \RuntimeException("gguf\\export(): no GGUF name for '$hf'");
        $t = $weights->get($hf);
        if ($a === 'llama' && (str_ends_with($g, 'attn_q.weight') || str_ends_with($g, 'attn_k.weight'))) {   /* convert_hf_to_gguf.py's permute: rotate-half pairs to adjacent pairs */
            $n = str_ends_with($g, 'attn_q.weight') ? $heads : $kvHeads;
            [$rows, $cols] = $t->shape->toArray();
            $t = new Reshape(new Permute(new Reshape($t, [$n, 2, intdiv($rows, 2 * $n), $cols]), [0, 2, 1, 3]), [$rows, $cols]);
        }
        $shape = $t->shape->toArray();
        if (count($shape) === 1) { $tensors[$g] = (new Cast($t, DType::Float32))->compute(); continue; }
        $tensors[$g] = match ($type) {
            'f32' => (new Cast($t, DType::Float32))->compute(),
            'f16' => (new Cast($t, DType::Float16))->compute(),
            'bf16' => (new Cast($t, DType::BFloat16))->compute(),
            default => (function () use ($t, $type, $shape, $hf) {
                /* llama-quantize's fallback: Q4_K needs rows of whole 256-blocks, else Q5_0, else (rows not of 32) F16; Q8_0 has none */
                $q = $type === 'q4_k' && end($shape) % 256 ? 'q5_0' : $type;
                if (end($shape) % 32) {
                    if ($type === 'q8_0') throw new \RuntimeException("gguf\\export(): '$hf' has rows of " . end($shape) . ' values, not whole Q8_0 blocks of 32');
                    return (new Cast($t, DType::Float16))->compute();
                }
                return ['type' => strtoupper($q), 'shape' => $shape, 'bytes' => fn() => \Skein\quantize_blocks((new Contiguous(new Cast($t, DType::Float32)))->compute(), $q)->buffer->toString()];
            })(),
        };
    }
    save($tensors, $path, $meta);
}


/** GGUF tensor names (after blk.N.) => Hugging Face names (after model.layers.N.): Llama, Qwen2, Qwen3 */
const HF_NAMES = [
    'attn_norm' => 'input_layernorm', 'ffn_norm' => 'post_attention_layernorm', 'attn_q_norm' => 'self_attn.q_norm', 'attn_k_norm' => 'self_attn.k_norm',
    'attn_q' => 'self_attn.q_proj', 'attn_k' => 'self_attn.k_proj', 'attn_v' => 'self_attn.v_proj', 'attn_output' => 'self_attn.o_proj',
    'ffn_gate' => 'mlp.gate_proj', 'ffn_up' => 'mlp.up_proj', 'ffn_down' => 'mlp.down_proj',
];

/**
 * Llama 3's rope_freqs as convert_hf_to_gguf.py computes them: torch Float32 arithmetic throughout (each operation rounded to Float32)
 */
function llama3_rope_freqs(int $dim, float $theta, array $rs): Tensor
{
    $f = fn(float $x) => unpack('g', pack('g', $x))[1];
    $factor = $f((float)$rs['factor']); $lo = $f((float)($rs['low_freq_factor'] ?? 1.0)); $hi = $f((float)($rs['high_freq_factor'] ?? 4.0));
    $old = (float)($rs['original_max_position_embeddings'] ?? 8192);
    $out = [];
    for ($i = 0; $i < $dim; $i += 2) {
        $freq = $f(1.0 / $f($theta ** $f($i / $dim)));
        $wl = $f($f(2 * M_PI) / $freq);
        if ($wl < $old / $hi) $out[] = 1.0;
        elseif ($wl > $old / $lo) $out[] = $factor;
        else {
            $sm = $f($f($f($f($old) / $wl) - $lo) / $f($hi - $lo));
            $out[] = $f(1.0 / $f($f($f(1.0 - $sm) / $factor) + $sm));
        }
    }
    return \Buffers\Buffer::fromString(pack('g*', ...$out))->view(DType::Float32, [count($out)]);
}

/**
 * The tokenizer metadata of a byte-level BPE tokenizer.json, as convert_hf_to_gguf.py writes it (model gpt2): the tokens by id (gaps: "[PAD<id>]"),
 * their types (1 normal, 3 control: special added tokens and added tokens that look special, 4 user-defined: other added tokens, 5 unused: the gaps), the merges ("a b"), the special token
 * ids and add_bos_token. The pre-tokenizer: "llama-bpe" for Llama 3's split pattern (others: not recognised here).
 */
function tokenizer_metadata(string $dir, int $vocabSize): array
{
    $j = json_decode(file_get_contents("$dir/tokenizer.json"), true, 512, JSON_THROW_ON_ERROR);
    if (($j['model']['type'] ?? '') !== 'BPE') throw new \RuntimeException("$dir/tokenizer.json is not a BPE tokenizer");
    $tc = is_file("$dir/tokenizer_config.json") ? json_decode(file_get_contents("$dir/tokenizer_config.json"), true) : [];
    $cfg = json_decode(file_get_contents("$dir/config.json"), true);
    $byId = array_flip($j['model']['vocab']);
    $added = [];
    foreach ($j['added_tokens'] ?? [] as $t) { $byId[$t['id']] = $t['content']; $added[$t['id']] = $t['special'] ?? false; }
    $tokens = $types = [];
    for ($i = 0; $i < $vocabSize; $i++) {
        if (!isset($byId[$i])) { $tokens[] = "[PAD$i]"; $types[] = 5; continue; }   /* (UNUSED) */
        $t = (string)$byId[$i];
        $tokens[] = $t;
        $looksSpecial = in_array($t, ['<pad>', '<mask>', '<2mass>', '[@BOS@]'], true) || (str_starts_with($t, '<|') && str_ends_with($t, '|>'))
            || (str_starts_with($t, '<｜') && str_ends_with($t, '｜>')) || str_starts_with($t, '<start_of_') || str_starts_with($t, '<end_of_');   /* (the converter's does_token_look_special) */
        $types[] = isset($added[$i]) ? ($added[$i] || $looksSpecial ? 3 : 4) : 1;   /* CONTROL, USER_DEFINED, NORMAL */
    }
    $merges = array_map(fn($m) => is_array($m) ? implode(' ', $m) : $m, $j['model']['merges'] ?? []);
    $split = json_encode($j['pre_tokenizer'] ?? null);
    $pre = match (true) {   /* (llama.cpp names a pre-tokenizer by the hash of its output; these are the split patterns of the two it calls so) */
        str_contains($split, '(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,3}') => 'llama-bpe',
        str_contains($split, '(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?') => 'qwen2',
        default => throw new \RuntimeException("$dir: a pre-tokenizer this exporter does not know (llama.cpp names it by the hash of its output)"),
    };
    $id = function (string $key) use ($tc, $byId, $cfg): ?int {
        $tok = $tc[$key] ?? null;
        if (is_array($tok)) $tok = $tok['content'] ?? null;
        if (is_string($tok) && ($i = array_search($tok, $byId, true)) !== false) return (int)$i;
        $v = $cfg[$key . '_id'] ?? null;
        return is_int($v) ? $v : null;
    };
    $m = ['tokenizer.ggml.model' => 'gpt2', 'tokenizer.ggml.pre' => $pre, 'tokenizer.ggml.tokens' => $tokens, 'tokenizer.ggml.token_type' => $types, 'tokenizer.ggml.merges' => $merges];
    foreach (['bos' => 'bos_token', 'eos' => 'eos_token', 'unknown' => 'unk_token', 'padding' => 'pad_token'] as $k => $key) if (($i = $id($key)) !== null) $m["tokenizer.ggml.{$k}_token_id"] = $i;
    $post = $j['post_processor'] ?? null;
    $bos = $tc['add_bos_token'] ?? (str_contains(json_encode($post), '"SpecialToken"') ? true : null);
    if ($bos !== null) $m['tokenizer.ggml.add_bos_token'] = (bool)$bos;
    if (isset($tc['add_eos_token'])) $m['tokenizer.ggml.add_eos_token'] = (bool)$tc['add_eos_token'];
    /* add_sep_token as gguf-py's SpecialVocab reads a TemplateProcessing: a special token between A and B of the pair template that is the eos or sep token */
    foreach ($post === null ? [] : ($post['type'] === 'Sequence' ? $post['processors'] : [$post]) as $p) {
        if (($p['type'] ?? '') !== 'TemplateProcessing') continue;
        $pair = array_map(fn($e) => $e['SpecialToken']['id'] ?? (isset($e['Sequence']) ? '<' . $e['Sequence']['id'] . '>' : null), $p['pair'] ?? []);
        $a = array_search('<A>', $pair, true); $b = array_search('<B>', $pair, true);
        if ($a !== false && $b !== false && $b > $a + 1) {
            $sepish = array_filter([$tc['eos_token'] ?? null, $tc['sep_token'] ?? null], 'is_string');
            $m['tokenizer.ggml.add_sep_token'] = in_array($pair[$a + 1], $sepish, true);
        }
    }
    if (isset($tc['chat_template']) && is_string($tc['chat_template'])) $m['tokenizer.chat_template'] = $tc['chat_template'];
    return $m;
}
