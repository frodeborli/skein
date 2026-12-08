<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};
use Skein\safetensors\Weights;

/**
 * (round 94) A model written as a SkeinLang recipe (models/<domain>/<name>.skein), built into Expressions through Skein\lang\build(): the base of
 * the generated facades (tools/gen-facades.php writes Skein\Llm\Qwen3_5 ...; docs/design/model-library.md). It holds what stays in the host:
 * the checkpoint's tensors (given to the recipe as its record `w`, each made only when the recipe reads it: vectors in Float32, the others in
 * $weightDtype, converted once and kept as Weights::converted() keeps them) and the configuration (the recipe's `cfg`, written once as JSON
 * where the recipe can `use` it). A facade's methods are one call() each.
 */
abstract class Recipe
{
    /** the recipe's path under the models directory ("llm/qwen3_5.skein"): the facade's */
    public const RECIPE = '';

    /** the models directory (null: the repository's models/, next to bindings/) */
    public static ?string $root = null;

    /** whether the recipe's positions read from data are checked (Skein\lang\build()'s 'checks'); a facade whose host vouches for them (token ids,
     *  slots) turns it off: CausalRecipe */
    protected bool $checks = true;

    /** the numerics its products are built for (Skein\lang\build()'s 'numerics': 'exact', or 'llama.cpp' / 'auto' / 'mixed', whose Q8_1
     *  activations the graph's setting 'numerics' resolves per device: give the graph that setting when it is added to a project) */
    public string $numerics = 'exact';

    /** whether call() asks the build for its notes, and keeps their messages in $explained (explain()) */
    protected bool $explaining = false;
    /** @var list<string> */
    protected array $explained = [];

    /** @var array<string, \Closure> the record `w`: a Closure per tensor */
    private array $w = [];
    private string $cfgFile;

    public function __construct(public readonly Weights $weights, public readonly array $config, public readonly DType $weightDtype = DType::Float32)
    {
        foreach ($weights->names() as $n) {
            if (str_ends_with($n, '.weight') && \Skein\models\Quantized::isQuantized($weights, $base = substr($n, 0, -7))) {
                // (round 95) a compressed-tensors 4-bit weight (Weights names it by its dequantisation, base.weight) as std's linear4 takes it:
                // base.weight_packed, the packed integers as a UInt4 [n, k] view; base.weight_scale as held; base.weight_zero_point repacked to
                // UInt4 [n, g] (the host's part of the format: model-library.md)
                foreach (['packed', 'scale', 'zero_point'] as $i => $f) if ($i < 2 || $weights->has("$base.weight_zero_point")) {
                    $this->w["$base.weight_$f"] = fn() => \Skein\models\Quantized::operands($weights, $base, $weightDtype)[$i];
                }
                continue;
            }
            // (vectors and block-quantised matrices in Float32, the compute dtype: a quantised weight is then its dequantisation read by the
            // product, cast(quantized, Float32), the form a backend fuses; other matrices as held)
            $dt = count($weights->shape($n)) <= 1 || $weights->quantFormat($n) !== null ? DType::Float32 : $weightDtype;
            $this->w[$n] = fn() => $weights->converted($n, $dt);
        }
        // (a null is a key the config does not set: left out, so that has(cfg, key) is false for it; GGUF configs carry rope_parameters: null)
        $strip = function (array $a) use (&$strip): array { foreach ($a as $k => $v) { if ($v === null) unset($a[$k]); elseif (is_array($v)) $a[$k] = $strip($v); } return $a; };
        $json = json_encode($strip($config), JSON_THROW_ON_ERROR | JSON_PRESERVE_ZERO_FRACTION);
        $dir = Weights::cacheDir() . '/recipes';
        if (!is_dir($dir)) @mkdir($dir, 0777, true);
        $this->cfgFile = (is_dir($dir) && is_writable($dir) ? $dir : sys_get_temp_dir()) . '/config-' . md5($json) . '.json';
        if (!is_file($this->cfgFile)) { $tmp = $this->cfgFile . '.' . getmypid(); file_put_contents($tmp, $json); rename($tmp, $this->cfgFile); }
    }

    /** the recipe file */
    public static function path(): string
    {
        return (self::$root ?? dirname(__DIR__, 4) . '/models') . '/' . static::RECIPE;
    }

    /** the recipe file this instance runs: the facade's (path()); a recipe given as a file (Skein\Llm\FileRecipe) is its own */
    protected function file(): string
    {
        return static::path();
    }

    /**
     * The recipe's function $fn of the config, called with $literals (values known when building: ints, floats, bools, strings, DTypes) and, when
     * it returns a function (a model: decoder(cfg) => (tokens, ...) => ...), that function called with $tensors (and the weights as `w`).
     * $options: Skein\lang\build()'s ('explain' => true: its notes say which calls became named operations).
     * @return array{outputs: array<string, Expression>, checks: list<array>, notes: list<array>}
     */
    protected function call(string $fn, array $literals = [], ?array $tensors = null, array $options = []): array
    {
        $path = $this->file();
        $args = implode('', array_map(fn($v) => ', ' . self::literal($v), $literals));
        $src = 'skein 1; use ' . json_encode($path) . " $fn; use " . json_encode($this->cfgFile) . " as cfg; $fn(cfg$args)";
        $r = \Skein\lang\build(dirname($path) . '/(facade).skein', $tensors === null ? [] : $tensors + ['w' => $this->w], $src, $options + ['checks' => $this->checks, 'numerics' => $this->numerics] + ($this->explaining ? ['explain' => true] : []));
        if ($this->explaining) array_push($this->explained, ...array_column($r['notes'], 'message'));
        return $r;
    }

    private static function literal(mixed $v): string
    {
        return match (true) {
            $v instanceof DType => match ($v) {
                DType::Float32 => 'f32', DType::Float16 => 'f16', DType::BFloat16 => 'bf16', DType::Float64 => 'f64', DType::Int64 => 'i64', DType::Int32 => 'i32',
                DType::Int8 => 'i8', DType::UInt8 => 'u8', DType::Bool => 'bool', default => throw new \ValueError("no SkeinLang dtype for {$v->name}"),
            },
            is_bool($v) => $v ? 'true' : 'false',
            is_int($v) => (string)$v,
            is_float($v) => is_finite($v) ? (str_contains($r = var_export($v, true), '.') || str_contains($r, 'E') ? $r : "$r.0") : throw new \ValueError('a literal must be finite'),
            is_string($v) => json_encode($v),
            default => throw new \TypeError('a literal of a recipe is an int, float, bool, string or DType, not ' . get_debug_type($v)),
        };
    }
}
