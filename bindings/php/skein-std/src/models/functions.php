<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\safetensors\Weights;

/** a Llama-family model from its weights and configuration */
function llama(Weights $weights, array $config, DType $dtype = DType::Float32): Llama
{
    return new Llama($weights, $config, $dtype);
}

/** a Qwen3.5 (text) model from its weights and configuration */
function qwen3_5(Weights $weights, array $config, DType $dtype = DType::Float32): Qwen3_5
{
    return new Qwen3_5($weights, $config, $dtype);
}

/**
 * The model of a model directory (config.json and safetensors), or of a GGUF file (llama, qwen2, qwen3, qwen3moe, gpt-oss, gemma3, qwen35, qwen35moe: Skein\gguf\Weights): dispatches on "model_type". The
 * language model only: a Qwen3.5 checkpoint's vision tower is QwenVision's (images in the prompt: QwenVision::prompt()); other towers are ignored.
 *
* @param ?DType $dtype the dtype the dense weights are held in (a checkpoint's other dtypes converted once) and of the key/value caches; null (the default): a
 *        GGUF file's own (general.file_type: Float16 for F16, BFloat16 for BF16, Float32 for the rest: its block formats are held as they are either way), a model
 *        directory's Float32 (tp round 2: a BF16 GGUF was held in Float32, twice its size, 28.6 GB asked of a 6 GB budget for Llama-3.1-8B); the activations are
 *        Float32 whatever it is (round 83, llama.cpp's definition of an F16 model: the products read the narrow weights as they are). The key/value caches of a GGUF model and of a BFloat16 model directory of the Llama
 *        class are Float16 when a bound of the keys and values from its weights is within Float16's range (round 101: kv_cache_dtype(); archs round 14: GGUF), else BFloat16
 *        (an architecture without a bound too); a Float16 or BFloat16 $dtype given by the caller (not the file's own) is a GGUF model's caches' dtype; explain() says why. A model being trained (weights: Skein\train\Parameters) computes in $dtype
 * @param string $numerics a GGUF model's products: "auto" (the default: per device: llama.cpp's under prefer 'speed' where the device has integer products of quantised activations, else exact),
 *        "exact" (the activation as it is) or "llama.cpp" (quantised to Q8_1 as llama.cpp's integer products do: CausalLM::__construct). Safetensors
 *        models: "exact", "mixed" or "auto": their 4-bit (compressed-tensors) products take a Q8_1 activation under 'mixed', which ggml-cuda and
 *        ggml-cpu run as llama.cpp's integer products of the weight's blocks; 'auto' resolves to that under prefer 'speed' on those devices, and to
 *        exact elsewhere; every other product is exact under all three
 * @param ?Weights $weights a model directory's weights read through another Weights (Skein\train\Parameters: the parameters as inputs, for training)
 * @param ?\Skein\Project $project the model's runtime, with $name, $rank, $slots, $devices and $settings: CausalLM::__construct() (Project::load() gives them)
 * @param ?string $recipe (archs round 11) a SkeinLang decoder (a .skein file: Skein\Llm\CausalRecipe's contract) that builds the model instead of a PHP class: a RecipeLM over
 *        the checkpoint's tensors under the names the recipe reads (a directory's: the Hugging Face names; a GGUF file's: the same, or its own when the recipe is for an
 *        architecture Skein has no mapping for). Null: the directory's model.skein when it has one, else the class of its model_type
 */
function load(string $dir, ?DType $dtype = null, string $numerics = 'auto', ?Weights $weights = null, ?\Skein\Project $project = null, ?string $name = null,
    string $rank = 'normal', int|string|null $slots = null, ?string $devices = null, array $settings = [], ?string $recipe = null): CausalLM
{
    $rt = ['numerics' => $numerics, 'project' => $project, 'name' => $name, 'rank' => $rank, 'slots' => $slots, 'devices' => $devices, 'settings' => $settings];
    $given = $dtype;
    $gguf = is_file($dir) && str_ends_with(strtolower($dir), '.gguf');
    if ($recipe === null && is_dir($dir) && is_file("$dir/model.skein")) $recipe = "$dir/model.skein";
    if ($gguf && $recipe === null) $weights = new \Skein\gguf\Weights($dir);   /* (a recipe opens the file itself: an architecture without a mapping must not fail here) */
    $dtype ??= $gguf && $recipe === null ? match ((int)($weights->file->metadata['general.file_type'] ?? 0)) { 1 => DType::Float16, 32 => DType::BFloat16, default => DType::Float32 } : DType::Float32;
    /* (round 83) the dense weights held in $dtype, the activations in Float32 (llama.cpp's F16 model): a product reads the narrow weight as it is,
     * no cast of an activation around every operation. A model being trained (its weights Skein\train\Parameters) computes in $dtype, as before */
    $compute = $weights instanceof \Skein\train\Parameters ? $dtype : DType::Float32;
    $rt += ['weightDtype' => $dtype];
    if ($recipe !== null) return recipe_model($dir, $recipe, $dtype, $compute, $numerics, $weights, $rt);
    if ($gguf) {   /* a GGUF file: its tensors under the Hugging Face names, its metadata as the configuration */
        if (in_array($weights->arch, ['bert', 'nomic-bert'], true)) throw new \RuntimeException("$dir is an embedding encoder ({$weights->arch}): Skein\\models\\encoder() loads those");
        /* (archs round 14) the caches: Float16 where a bound of the keys and values from the weights proves them within its range (Llama::kvBound(): every family's
         * attention layers, learned once per file: kv_bound()), else BFloat16, which has Float32's range; a Float16 or BFloat16 $dtype is the caller's and wins.
         * Only what kvBound() cannot bound (a layout it does not know) is BFloat16 without a proof */
        $note = null;
        $cache = function (bool $offsetDefault = false, bool $vUnit = false) use ($given, $weights, $dir, &$note): DType {
            if ($given === DType::Float16 || $given === DType::BFloat16) return $given;
            $b = kv_bound($dir, $weights, $weights->config(), 'model.', $offsetDefault, $vUnit);
            if ($b !== null && is_finite($b) && $b < 65504.0) { $note = sprintf('caches in Float16: its keys and values are at most %.4g in magnitude (a bound from its weights), within Float16\'s range', $b); return DType::Float16; }
            $note = $b === null ? 'caches in BFloat16: no bound of its keys and values is known for this layout (Float16 is not proven to hold them)'
                : sprintf('caches in BFloat16: a bound of its keys and values from its weights is %.4g, past Float16\'s range', $b);
            return DType::BFloat16;
        };
        $m = match ($weights->family) {
            'nemotron_h' => new NemotronH($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt),
            'lfm3' => new Lfm3($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt),
            'gemma4' => new Gemma4($weights, $weights->config(), $compute, ...['cacheDtype' => $cache(true, true)] + $rt),
            'gemma', 'gemma2', 'gemma3' => new Gemma3($weights, $weights->config(), $compute, ...['cacheDtype' => $cache(true)] + $rt),
            'gpt_oss' => new GptOss($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt),
            'qwen3moe' => new Qwen3Moe($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt),
            'qwen4exp' => new Qwen4Exp($weights, $weights->config(), $compute, 'model.', ...['cacheDtype' => $cache(true)] + $rt),
            'qwen35', 'qwen35moe' => new Qwen3_5($weights, $weights->config(), $compute, 'model.', ...['cacheDtype' => $cache(true)] + $rt),
            default => isset($weights->file->metadata["{$weights->arch}.expert_count"]) ? new Qwen3Moe($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt)   // (Mixtral: the llama architecture with experts)
                : new Llama($weights, $weights->config(), $compute, ...['cacheDtype' => $cache()] + $rt),
        };
        if ($note !== null) $m->cacheNote = $note;
        $m->cacheLayout = 'positions';   // llama.cpp's layout of the caches (ggml fuses the rope with the cache write)
        return $m;
    }
    if ($numerics === 'llama.cpp') throw new \ValueError("numerics 'llama.cpp' is for GGUF files; a model directory is 'exact', 'mixed' or 'auto' (its 4-bit products: Q8_1 activations under 'mixed')");
    $config = internal\config($dir);
    $weights ??= new Weights($dir);
    $type = $config['model_type'] ?? '';
    $qp = $weights->has('model.language_model.embed_tokens.weight') ? 'model.language_model.' : 'model.';
    if (in_array($type, ['qwen3_5', 'qwen3_5_text'], true) && !$weights instanceof \Skein\train\Parameters && !getenv('SKEIN_GDN_GROUPED')) {
        [$weights, $config] = Qwen3_5::tiled($weights, $config, $qp);   // (ternary round 3) the value heads in the tiled order: the delta rule on ggml-cuda's tensor cores (SKEIN_GDN_GROUPED=1: as the checkpoint has them)
    }
    $m = match (true) {
        in_array($type, ['qwen3_5', 'qwen3_5_text'], true) => new Qwen3_5($weights, $config, $compute, $qp, ...['cacheDtype' => kv_cache_dtype($dtype, $weights, $config, $note, $dir, $qp, true)] + $rt),
        in_array($type, ['llama', 'mistral', 'qwen2', 'qwen3', 'smollm3'], true) => new Llama($weights, $config, $compute, ...['cacheDtype' => kv_cache_dtype($dtype, $weights, $config, $note, $dir)] + $rt),
        /* (archs round 6) the text model of Qwen2.5-VL (model.layers.*) and Qwen3-VL (model.language_model.layers.*, its configuration under text_config): a text prompt gives M-RoPE the same position
         * in all three of its streams, which is plain RoPE; the vision tower's tensors are not read */
        in_array($type, ['qwen2_5_vl', 'qwen3_vl_text', 'qwen3_vl'], true) => (function () use ($type, $weights, $config, $compute, $dtype, $rt, $dir, &$note) {
            if ($type !== 'qwen2_5_vl') $weights = $weights->renamed('model.language_model.', 'model.');
            $config = ['rope_scaling' => null, 'rope_parameters' => null] + $config;
            return new Llama($weights, $config, $compute, ...['cacheDtype' => kv_cache_dtype($dtype, $weights, $config, $note, $dir)] + $rt);
        })(),
        default => throw new \RuntimeException("No model builder for the model_type '$type'"),
    };
    $m->source = $dir;
    if (isset($note)) $m->cacheNote = $note;
    return $m;
}

/**
 * (archs round 11) A recipe's test run against a loaded model: $test is the test file's content (skein-recipes' *.test.json: prompt_ids and output_ids, sampling
 * "greedy"; a path to the file reads it) and the model decodes greedily from prompt_ids for as many tokens as output_ids has. The result: ok, expected, got,
 * and first_difference (the index of the first token that differs, null when they all match). The model is whatever load() gave: the recipe's, or a class for
 * the same checkpoint to compare against. $options: the Generator's (default: its backend choice)
 *
 * @return array{ok: bool, expected: list<int>, got: list<int>, first_difference: ?int}
 */
function verify(CausalLM $model, array|string $test, array $options = []): array
{
    if (is_string($test)) $test = json_decode(file_get_contents($test), true, 512, JSON_THROW_ON_ERROR);
    if (($test['sampling'] ?? 'greedy') !== 'greedy') throw new \InvalidArgumentException("verify(): sampling '{$test['sampling']}' is not greedy");
    $want = array_map('intval', $test['output_ids'] ?? throw new \InvalidArgumentException('verify(): the test has no output_ids'));
    $prompt = array_map('intval', $test['prompt_ids'] ?? throw new \InvalidArgumentException('verify(): the test has no prompt_ids'));
    $got = iterator_to_array((new Generator($model, count($prompt) + count($want) + 1, $options))->generate($prompt, count($want)), false);
    $at = null;
    foreach ($want as $i => $t) if (($got[$i] ?? null) !== $t) { $at = $i; break; }
    return ['ok' => $at === null && count($got) === count($want), 'expected' => $want, 'got' => $got, 'first_difference' => $at];
}

/** (archs round 11) a RecipeLM of the checkpoint $dir (a model directory or a GGUF file) run by the recipe file $recipe: load()'s $recipe */
function recipe_model(string $dir, string $recipe, DType $dtype, DType $compute, string $numerics, ?Weights $weights, array $rt): RecipeLM
{
    if (is_file($dir) && str_ends_with(strtolower($dir), '.gguf')) {
        $weights = new \Skein\gguf\Weights($dir, own: true);
        $config = $weights->config();
        $cache = DType::Float16;
    } else {
        $config = internal\config($dir);
        $weights ??= new Weights($dir);
        $cache = $dtype;
    }
    if ($numerics === 'llama.cpp' && !$weights instanceof \Skein\gguf\Weights) throw new \ValueError("numerics 'llama.cpp' is for GGUF files");
    $r = new \Skein\Llm\FileRecipe($recipe, $weights, $config, $dtype, $cache);
    $m = new RecipeLM($weights, $config, $r, $compute, $cache, ...array_filter($rt, fn($v, $k) => $k !== 'slots' || $v !== null, ARRAY_FILTER_USE_BOTH) + ['slots' => 1]);   // (a recipe's decoder is the batch form: one slot unless asked for more; the slots asked win: compiler 4)
    if ($weights instanceof \Skein\gguf\Weights) $m->cacheLayout = 'positions';   // (llama.cpp's layout of the caches)
    else $m->source = $dir;
    return $m;
}

/**
 * (round 101) the key/value caches' dtype of a model directory loaded in $dtype: BFloat16 checkpoints keep Float16 caches (llama.cpp's; the
 * decode attention reads Float16 pools on the tensor cores) when Llama::kvBound() shows every key and value within Float16's range, with a
 * note explain() shows; else, and for other dtypes, $dtype. A model being trained keeps $dtype.
 */
function kv_cache_dtype(DType $dtype, Weights $weights, array $config, ?string &$note = null, string $src = '', string $prefix = 'model.', bool $offsetDefault = false, bool $vUnit = false): DType
{
    if ($dtype !== DType::BFloat16 || $weights instanceof \Skein\train\Parameters) return $dtype;
    $b = kv_bound($src, $weights, $config, $prefix, $offsetDefault, $vUnit);
    if ($b === null) { $note = 'caches in BFloat16, the checkpoint\'s dtype (no bound of its keys and values is known for this layout)'; return $dtype; }
    if (is_finite($b) && $b < 65504.0) {
        $note = sprintf('caches in Float16, not the checkpoint\'s BFloat16: its keys and values are at most %.4g in magnitude (a bound from its weights), within Float16\'s range', $b);
        return DType::Float16;
    }
    $note = sprintf('caches in BFloat16, the checkpoint\'s dtype: a bound of its keys and values from its weights is %.4g, past Float16\'s range', $b);
    return $dtype;
}

/**
 * (archs round 14) Llama::kvBound() of a checkpoint, learned once per file in the tuning cache (Tune::kvBound(): keyed by the path, the size and modification time of its
 * files, its configuration and the options), so a load that has seen the file adds a read of the cache
 */
function kv_bound(string $src, Weights $weights, array $config, string $prefix, bool $offsetDefault, bool $vUnit = false): ?float
{
    $sig = '';
    if (is_file($src)) $sig = filesize($src) . '|' . filemtime($src);
    elseif ($src !== '') foreach (array_merge(glob("$src/*.safetensors") ?: [], glob("$src/config.json") ?: []) as $f) $sig .= basename($f) . ':' . filesize($f) . ':' . filemtime($f) . ';';
    if ($sig === '') return Llama::kvBound($weights, $config, $prefix, $offsetDefault, $vUnit);   // (no file to key a cache by)
    $key = implode('|', ['v1', realpath($src) ?: $src, md5($sig), md5(json_encode($config)), $prefix, (int)$offsetDefault, (int)$vUnit]);
    return Tune::kvBound($key, fn() => Llama::kvBound($weights, $config, $prefix, $offsetDefault, $vUnit));
}

/**
 * The rotary frequency divisors of a configuration's rope_scaling (rope_parameters), Rope's freq_factors (Float32 [dim / 2]), or null for none:
 * "llama3" (llama3_freq_factors()) and "linear" (every frequency divided by the factor: the positions divided by it, as transformers' linear
 * scaling and llama.cpp's freq_scale). Another type (yarn, dynamic, ...) is a RuntimeException: ignored, it gave other attention than the
 * model's (round 100: Gemma 3's global layers, linear 8, ran unscaled).
 */
function rope_freq_factors(int $dim, float $theta, ?array $rs): ?\Buffers\Tensor
{
    $type = $rs === null ? 'default' : ($rs['rope_type'] ?? $rs['type'] ?? 'default');
    $factor = (float)($rs['factor'] ?? 1.0);
    return match ($type) {
        'default' => null,
        'llama3' => llama3_freq_factors($dim, $theta, $rs),
        'yarn' => $factor == 1.0 ? null : yarn_freq_factors($dim, $theta, $rs),
        'linear' => $factor == 1.0 ? null : \Buffers\Buffer::fromString(pack('g*', ...array_fill(0, intdiv($dim, 2), $factor)))->view(\Buffers\DType::Float32, [intdiv($dim, 2)]),
        default => throw new \RuntimeException("The rotary scaling '$type' is not supported (default, linear, llama3 and yarn are)"),
    };
}

/**
 * YaRN's rotary frequency scaling (ggml's rope_yarn with ext_factor 1 and freq_scale 1 / factor, llama.cpp's; transformers' _compute_yarn_parameters) as
 * divisors of the frequencies: a frequency below dimension `low` of the correction range is kept (extrapolated), above `high` divided by the factor
 * (interpolated), a linear ramp between. The magnitude scale of the rotated values is rope_attn_factor().
 */
function yarn_freq_factors(int $dim, float $theta, array $rs): \Buffers\Tensor
{
    $factor = (float)$rs['factor'];
    $old = (float)($rs['original_max_position_embeddings'] ?? 4096);
    $corr = fn(float $rot) => $dim * log($old / ($rot * 2 * M_PI)) / (2 * log($theta));
    $low = max(0.0, floor($corr((float)($rs['beta_fast'] ?? 32.0))));
    $high = min((float)($dim - 1), ceil($corr((float)($rs['beta_slow'] ?? 1.0))));
    $out = [];
    for ($i = 0; $i < intdiv($dim, 2); $i++) {
        $r = 1 - min(1.0, max(0.0, ($i - $low) / max(0.001, $high - $low)));   // 1: extrapolated (kept), 0: interpolated (divided by the factor)
        $out[] = 1.0 / ((1 - $r) / $factor + $r);
    }
    return \Buffers\Buffer::fromString(pack('g*', ...$out))->view(\Buffers\DType::Float32, [count($out)]);
}

/** the magnitude scale of the rotated values of a configuration: its rope_attn_factor, times YaRN's 1 + 0.1 ln(factor) (rope_scaling attention_factor) when the rope_scaling is yarn */
function rope_attn_factor(array $c): float
{
    $f = (float)($c['rope_attn_factor'] ?? 1.0);
    $rs = $c['rope_scaling'] ?? $c['rope_parameters'] ?? null;
    if (is_array($rs) && ($rs['rope_type'] ?? $rs['type'] ?? '') === 'yarn' && (float)($rs['factor'] ?? 1.0) != 1.0) $f *= (float)($rs['attention_factor'] ?? 1.0 + 0.1 * log((float)$rs['factor']));
    return $f;
}

/**
 * Llama 3's rotary frequency scaling (transformers' _compute_llama3_parameters) as divisors of the frequencies (a Float32 [dim / 2] Tensor, rope()'s
 * freq_factors, what GGUF files carry as rope_freqs): long wavelengths divided by factor, short ones kept, a smooth blend between.
 */
function llama3_freq_factors(int $dim, float $theta, array $rs): \Buffers\Tensor
{
    $factor = (float)$rs['factor']; $lo = (float)($rs['low_freq_factor'] ?? 1.0); $hi = (float)($rs['high_freq_factor'] ?? 4.0);
    $old = (float)($rs['original_max_position_embeddings'] ?? 8192);
    $out = [];
    for ($i = 0; $i < $dim; $i += 2) {
        $inv = 1.0 / $theta ** ($i / $dim);
        $wl = 2 * M_PI / $inv;
        if ($wl < $old / $hi) $s = $inv;
        elseif ($wl > $old / $lo) $s = $inv / $factor;
        else { $sm = ($old / $wl - $lo) / ($hi - $lo); $s = (1 - $sm) * $inv / $factor + $sm * $inv; }
        $out[] = $inv / $s;
    }
    return \Buffers\Buffer::fromString(pack('g*', ...$out))->view(\Buffers\DType::Float32, [count($out)]);
}


/** (cleanup 8b) the device libskein picks for a backend's work ('ggml-cuda:0': Skein\devices()' mark: a GPU, the one with the most free memory,
 *  else the backend's CPU device); null: the backend has none. The default device of the Generator, Encoder and DecoderEmbedder */
function default_device(string $backend): ?string
{
    foreach (\Skein\devices() as $d) if ($d['backend'] === $backend && $d['default']) return $d['name'];
    return null;
}

/** The embedding model of a GGUF file of the architectures bert and nomic-bert: its embed() gives the pooled, L2-normalised embedding of a text. $options: the Project's backend and device (default: default_device()) */
function encoder(string $gguf, array $options = ['backend' => 'ggml']): Encoder
{
    return new Encoder(new \Skein\gguf\Weights($gguf), $options);
}

/** An embedding model that is a decoder (a GGUF qwen3 with a pooling type: Qwen3-Embedding): embed() gives the pooled, L2-normalised embedding of a text */
function decoder_embedder(string $gguf, array $options = ['backend' => 'ggml']): DecoderEmbedder
{
    return new DecoderEmbedder(load($gguf), $options);
}
