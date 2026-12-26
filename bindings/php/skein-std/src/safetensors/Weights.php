<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\safetensors;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Cast, Concat, Contiguous, Expression, Quantized, Reshape, Take};

/**
 * The tensors of a safetensors model (one file, or the shards named by model.safetensors.index.json), as read-only Tensors over memory mapped files: nothing is read until it is used,
 * and the page cache is shared with every other process that maps the same weights. libskein reads the files (Skein\tensors_info(), Skein\load()): the tensors of a
 * quantised layout (AWQ, GPTQ, compressed-tensors, FP8 with scales, MXFP4, NVFP4, MLX) are one tensor under the dense name, whose Expression quantized() is (a block format
 * where it holds the values, else the dequantisation) and converted() casts; their stored parts stay readable by get(). A subclass gives other files' tensors the same way
 * (Skein\gguf\Weights), including block-quantised ones, which are Expressions (Skein\Quantized) that converted() dequantises.
 */
class Weights
{
    /** @var array<string, array{file?: string, dtype: ?DType, shape: list<int>, offset?: int, length?: int, dtypeName: string, quant?: string, layout?: string}> quant: a GGUF block format; layout: a quantised layout libskein reads */
    protected array $entries = [];
    /** @var array<string, array<string, string>> the __metadata__ of each file */
    public readonly array $metadata;
    /** @var ?list<string> the names load() gives (the stored parts of the quantised layouts are left out); null: every entry */
    private ?array $names = null;
    /** @var array<string, Tensor> */
    private array $cache = [];
    /** (issue #31) cacheDir() when the weights were opened: derived() keeps its files there, also when a graph is made after the load, the
     * environment changed since (a server that sets SKEIN_STD_CACHE_DIR around a model's load) */
    private string $cacheDir;

    /** @param string $path a .safetensors file, or a directory with model.safetensors or model.safetensors.index.json; $entries: the directory of another file (a subclass) */
    public function __construct(public readonly string $path, ?array $entries = null)
    {
        $this->cacheDir = self::cacheDir();
        if ($entries !== null) {
            $this->entries = $entries;
            $this->metadata = [];
            return;
        }
        $info = \Skein\tensors_info($path);
        if ($info['format'] !== 'safetensors') {
            throw new \RuntimeException("$path is not a safetensors checkpoint (it is {$info['format']})");
        }
        $this->metadata = $info['metadata'];
        foreach ($info['stored'] as $name => $t) {
            $this->entries[$name] = ['file' => $t['file'], 'dtype' => DType::tryFrom($t['dtype']), 'shape' => $t['shape'], 'offset' => $t['offset'], 'length' => $t['length'], 'dtypeName' => $t['dtype']];
        }
        foreach ($info['tensors'] as $name => $t) {
            if ($t['layout'] !== 'dense') {
                // (round 90) its bytes: its stored parts' (byteLength() of an AWQ checkpoint failed, and with it slots: 'auto' and the Generator's batch budget)
                $len = 0;
                foreach ($t['parts'] ?? [] as $part) $len += $info['stored'][$part]['length'] ?? 0;
                $this->entries[$name] = ['dtype' => null, 'shape' => $t['shape'], 'dtypeName' => $t['layout'], 'layout' => $t['layout'], 'length' => $len];
            }
        }
        $this->names = array_keys($info['tensors']);
    }

    /**
     * (archs round 6) the tensors of the names that start with $from, as $to followed by the rest (the language model of a multimodal checkpoint, 'model.language_model.' as 'model.'), and the
     * tensors outside 'model.' (lm_head) as they are; the others (the vision tower) are left out
     */
    public function renamed(string $from, string $to): static
    {
        $e = [];
        foreach ($this->entries as $n => $t) {
            if (str_starts_with($n, $from)) $e[$to . substr($n, strlen($from))] = $t;
            elseif (!str_starts_with($n, 'model.')) $e[$n] = $t;
        }
        return new static($this->path, $e);
    }

    /** @return list<string> */
    public function names(): array
    {
        return $this->names ?? array_keys($this->entries);
    }

    /** the quantised layout of a tensor ("awq", "gptq", "compressed-tensors", "fp8", "mxfp4", "nvfp4", "mlx" ...), or null for one stored as it is */
    public function layout(string $name): ?string
    {
        return ($this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'"))['layout'] ?? null;
    }

    /**
     * A transform folded into a weight that its input must undergo (GGUF files with prism.hadamard: bonsai-2): null, or ['block' => B,
     * 'signs' => ?list<int>]: the product reads H_B(D x), the input's signs flipped by D (+1/-1 per feature), then rotated per block of B
     * features by the normalised Sylvester-Walsh-Hadamard matrix H_B (H_B H_B = I). With $inverse: the transform a row looked up in the table
     * $name needs, D (H_B z). 'perm' => [a, b, c] (prism.hadamard.gdn_v_grouped) first reorders the input's features from [a, b, c] to [b, a, c]
     * (row-major). Other files: none.
     */
    public function rotation(string $name, bool $inverse = false): ?array
    {
        return null;
    }

    public function has(string $name): bool
    {
        return isset($this->entries[$name]);
    }

    /** the dtype of the tensor in the file (a block-quantised one or a quantised layout: Float32, the dtype it dequantises to; quantFormat() and layout() say the format) */
    public function dtype(string $name): DType
    {
        return ($this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'"))['dtype'] ?? DType::Float32;
    }

    /** @return list<int> */
    public function shape(string $name): array
    {
        return ($this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'"))['shape'];
    }

    /** the bytes the tensor takes in the file */
    public function byteLength(string $name): int
    {
        return ($this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'"))['length'];
    }

    /** the block-quantised format of a tensor ("q4_0", ...), or null for a dense one */
    public function quantFormat(string $name): ?string
    {
        return ($this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'"))['quant'] ?? null;
    }

    /** @var array<string, Expression> */
    private array $quantized = [];

    /** @var array<string, Tensor> the blocks of asBlocks() */
    private array $blocks = [];

    /**
     * (round 98) From here on the dense tensor $name (its last dimension whole blocks: 256 for "q4_k", 32 for "q8_0" and "q5_0") is read as GGUF blocks
     * of $format, made by Skein\quantize_blocks() (llama.cpp's reference quantisation) and kept in the cache directory: quantFormat($name) is $format,
     * quantized($name) and converted() read the blocks. For weights whose products may be approximate without changing a result: those of a draft
     * (Qwen3_5::speculative(): what the multi-token-prediction head drafts is checked by the model).
     */
    public function asBlocks(string $name, string $format): void
    {
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
        if (isset($e['quant']) || isset($e['layout'])) {
            return;
        }
        $make = fn() => \Skein\quantize_blocks($this->get($name)->convert(DType::Float32), $format)->buffer;
        $bytes = intdiv(array_product($e['shape']), self::BLOCK[$format][0]) * self::BLOCK[$format][1];
        $buf = isset($this->replaced[$name]) ? $make()->readOnly() : $this->derived($name, 'blocks-' . $format, $bytes, $make);
        $this->blocks[$name] = $buf->view(DType::UInt8, [$bytes]);
        $this->entries[$name]['quant'] = $format;
        unset($this->converted[$name . '|' . DType::Float32->name], $this->converted[$name . '|' . DType::Float16->name], $this->converted[$name . '|' . DType::BFloat16->name]);
    }

    /** per GGUF block format that asBlocks() makes: the values and the bytes of a block */
    private const BLOCK = ['q4_k' => [256, 144], 'q8_0' => [32, 34], 'q5_0' => [32, 22]];

    /** a block-quantised tensor as an Expression over its mapped bytes (Skein\Quantized): only cast() reads it; a quantised layout: libskein's Expression of it (Skein\load()) */
    public function quantized(string $name): Expression
    {
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
        if (isset($e['layout'])) {
            return $this->quantized[$name] ??= (function () use ($name) {
                $v = \Skein\load($this->path, ['names' => [$name]])->outputs[$name];
                return $v instanceof Expression ? $v : new Contiguous($v);
            })();
        }
        if (!isset($e['quant'])) {
            throw new \LogicException("'$name' is not block-quantised");
        }
        if (isset($this->blocks[$name])) {
            return $this->quantized[$name] ??= new Quantized($this->blocks[$name], $e['quant'], $e['shape']);
        }
        return $this->quantized[$name] ??= new Quantized(Buffer::fromFile($e['file'], $e['offset'], $e['length'])->view(DType::UInt8, [$e['length']]), $e['quant'], $e['shape']);
    }

    /**
     * (ternary round 3) These weights with tensors of the file reordered along an axis, block by block: name => [axis, block, order], where block is
     * the elements of the axis a block has and order lists, for each block of the new tensor, the block of the file's tensor it is (a permutation).
     * A new object; get() gives the reordered tensor as an Expression (take() of the file's tensor by the blocks' order, reorder()): libskein
     * computes it once, as a derived weight (parameter folding, ternary round 5), and a skein-node computes it from its own copy of the file, so
     * no cache file is made for it. For a stored tensor (a dense one, or a stored part of a quantised layout read by get()); not for a GGUF block
     * format or a layout libskein reads whole. reorderOf() and stored() give the order and the file's tensor (a part read in another view).
     */
    public function reordered(array $orders): static
    {
        $c = clone $this;
        foreach ($orders as $name => [$axis, $block, $order]) {
            $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
            if (isset($e['quant']) || isset($e['layout']) || isset($e['reorder']) || isset($this->replaced[$name])) {
                throw new \LogicException("reordered(): '$name' is not a stored tensor of the file (a block format, a layout, replaced or reordered already)");
            }
            $sorted = $order;
            sort($sorted);
            if ($block < 1 || !isset($e['shape'][$axis]) || count($order) * $block !== $e['shape'][$axis] || $sorted !== range(0, count($order) - 1)) {
                throw new \ValueError("reordered(): '$name' (shape " . json_encode($e['shape']) . ") has no permutation of " . count($order) . " blocks of $block along axis $axis");
            }
            $c->entries[$name]['reorder'] = [$axis, $block, $order];
            $c->entries[$name]['variant'] = 'r' . md5(json_encode([$axis, $block, $order]));
            unset($c->cache[$name]);
            foreach (array_keys($c->converted) as $k) if (str_starts_with($k, "$name|")) unset($c->converted[$k]);
        }
        $c->stackedCache = [];
        return $c;
    }

    /** what tells this tensor from the file's when it is not read as it is there ('' when it is): reordered()'s order; part of the keys of what is made from it */
    public function variant(string $name): string
    {
        return $this->entries[$name]['variant'] ?? '';
    }

    /** @var array<string, true> tensors given by withTensors() (not the file's: never in the conversion cache) */
    private array $replaced = [];

    /**
     * These weights with some tensors replaced (name => Tensor of the same shape: a fine-tuned layer, LoRA adapters merged): a new object; the file and
     * the other tensors are shared.
     */
    public function withTensors(array $tensors): static
    {
        $c = clone $this;
        $c->stackedCache = [];
        foreach ($tensors as $name => $t) {
            if (!isset($this->entries[$name])) throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
            if ($t->shape->toArray() !== $this->entries[$name]['shape']) throw new \ValueError("withTensors(): '$name' has the shape " . json_encode($this->entries[$name]['shape']));
            $c->cache[$name] = $t;
            $c->replaced[$name] = true;
            foreach (array_keys($c->converted) as $k) if (str_starts_with($k, "$name|")) unset($c->converted[$k]);
        }
        return $c;
    }

    /**
     * The tensor: read-only, mapped, contiguous (a copy in memory when the file places it at an offset not aligned to its element size); a reordered
     * one (reordered()) as the Expression that reorders the file's tensor. The same object for every call.
     */
    public function get(string $name): Tensor|Expression
    {
        if (isset($this->cache[$name])) {
            return $this->cache[$name];
        }
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
        if (isset($e['quant']) || isset($e['layout'])) {
            throw new \LogicException("'$name' is block-quantised (" . ($e['quant'] ?? $e['layout']) . "): converted() dequantises it, quantized() is the Expression");
        }
        $t = $this->stored($name);
        if (isset($e['reorder'])) {   /* reordered(): the blocks taken in their new order, in the graph (libskein folds it into a weight of its own) */
            [$axis, $block, $order] = $e['reorder'];
            $t = self::reorder($t, $axis, $block, $order);
        }
        return $this->cache[$name] = $t;
    }

    /** the tensor as the file stores it (not reordered: reorderOf() says how get() reorders it): read-only, mapped, contiguous */
    public function stored(string $name): Tensor
    {
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name'");
        if (isset($this->cache[$name]) && $this->cache[$name] instanceof Tensor && !isset($e['reorder'])) return $this->cache[$name];
        if (isset($e['quant']) || isset($e['layout'])) {
            throw new \LogicException("'$name' is block-quantised (" . ($e['quant'] ?? $e['layout']) . "): converted() dequantises it, quantized() is the Expression");
        }
        $dt = $e['dtype'] ?? throw new \RuntimeException("{$this->path}: tensor '$name' has the dtype {$e['dtypeName']}, which Buffers does not have");
        $buf = $e['length'] > 0 ? Buffer::fromFile($e['file'], $e['offset'], $e['length']) : Buffer::fromString("\0");
        $t = $buf->view($dt, $e['shape']);
        $size = $dt->byteSize();
        if ($size !== null && $size > 1 && $e['offset'] % $size !== 0) $t = $t->convert($dt)->buffer->readOnly()->view($dt, $e['shape']);   /* (a file that places it off its element size's alignment: an aligned copy) */
        return $t;
    }

    /** reordered()'s order of the tensor: [axis, block, order], or null when get() reads it as the file stores it */
    public function reorderOf(string $name): ?array
    {
        return $this->entries[$name]['reorder'] ?? null;
    }

    /**
     * $t with the blocks of $block elements along $axis taken in the order $order (for each block of the result, the block of $t it is): an
     * Expression of a take by a read-only index, which libskein computes once when $t is a weight (parameter folding).
     */
    public static function reorder(Tensor|Expression $t, int $axis, int $block, array $order): Expression
    {
        $shape = $t->shape->toArray();
        $view = [(int)array_product(array_slice($shape, 0, $axis)), count($order), $block * (int)array_product(array_slice($shape, $axis + 1))];
        $idx = Buffer::fromString(pack('q*', ...$order))->readOnly()->view(DType::Int64, [count($order)]);
        return new Reshape(new Take(new Reshape($t, $view), $idx, 1), $shape);
    }

    /** @var array<string, Tensor|Expression> */
    private array $converted = [];

    /**
     * The tensor in another dtype, computed once and kept (read-only, contiguous): a cast left in the graph would run again at every step, because a backend does not fold it
     * for weights that are mapped (the constant is not in the model).
     *
     * Large conversions are kept in a cache directory (SKEIN_STD_CACHE_DIR, default ~/.cache/skein-std), keyed by the checkpoint file (path, size, modification time), the tensor and
     * the dtype, and mapped from there: the pages are the kernel's to drop and to reload from disk (a converted 27B takes 11 GB of anonymous memory otherwise), and a second process
     * does not convert again. Without a writable cache directory the copy lives in memory.
     *
     * A block-quantised tensor gives an Expression: its dequantisation, cast($this->quantized($name), $dtype), in the graph (a backend runs it whole with the product
     * that reads it, or folds it into the weight once; the 4-bit bytes are what is mapped).
     */
    public function converted(string $name, DType $dtype): Tensor|Expression
    {
        if (isset($this->entries[$name]['quant']) || isset($this->entries[$name]['layout'])) {
            return $this->converted[$name . '|' . $dtype->name] ??= new Cast($this->quantized($name), $dtype);
        }
        $t = $this->get($name);
        if ($t->dtype === $dtype) {
            return $t;
        }
        if ($t instanceof Expression) return $this->converted[$name . '|' . $dtype->name] ??= new Cast($t, $dtype);   /* (reordered: libskein folds the cast with the reorder) */
        if (isset($this->replaced[$name])) return $this->converted[$name . '|' . $dtype->name] ??= $t->convert($dtype);
        return $this->converted[$name . '|' . $dtype->name] ??= $this->convertCached($name, $t, $dtype);
    }

    /** @var array<string, Tensor> */
    private array $stackedCache = [];

    /**
     * The tensors $names (the same shape) as one [count, ...] tensor in $dtype: the weights of every layer of a model, which a scan over the layers reads a row of
     * (CausalLM::$scanLayers). Copied once, kept in the cache directory and mapped from there like converted() (a device holds this copy instead of the
     * layers' own tensors).
     */
    public function stacked(array $names, DType $dtype): Tensor|Expression
    {
        $key = implode(',', $names) . '|' . $dtype->name . implode('', array_map($this->variant(...), $names));
        if (isset($this->stackedCache[$key])) return $this->stackedCache[$key];
        $shape = $this->shape($names[0]);
        foreach ($names as $n) if ($this->shape($n) !== $shape) throw new \ValueError("stacked(): '$n' has another shape than '{$names[0]}'");
        $full = [count($names), ...$shape];
        $bytes = array_product($full) * $dtype->byteSize();
        $make = function () use ($names, $dtype, $shape) {
            $parts = array_map(fn($n) => new Reshape(new Cast($this->get($n), $dtype), [1, ...$shape]), $names);   // (the file's tensors: not converted(), which a subclass makes parameters of)
            return \Skein\internal\reference()->compute(new \Skein\Graph(['s' => new Concat($parts, 0)]))[0]->buffer;
        };
        $replaced = false;
        foreach ($names as $n) $replaced = $replaced || isset($this->replaced[$n]);
        $buf = $replaced ? $make()->readOnly()   /* (withTensors(): not the file's: not kept in the cache directory) */
            : $this->derived($names[0], 'stacked-' . count($names) . '-' . md5($key) . '-' . $dtype->name, $bytes, $make);
        return $this->stackedCache[$key] = $buf->view($dtype, $full);
    }

    private function convertCached(string $name, Tensor $t, DType $dtype): Tensor
    {
        $bytes = array_product($t->shape->toArray()) * $dtype->byteSize();
        $buf = $this->derived($name, 'to-' . $dtype->name, $bytes, fn() => $t->convert($dtype)->buffer);
        return $buf->view($dtype, $t->shape->toArray());
    }

    /**
     * A read-only buffer of $bytes bytes made from the tensor $name of the checkpoint by $make (which returns a Buffer): kept in the cache directory when it is large, keyed by
     * the checkpoint file, the tensor and $kind, and mapped from there (see converted()).
     *
     * @param callable(): Buffer $make
     */
    /** SKEIN_STD_CACHE_DIR, default ~/.cache/skein-std */
    public static function cacheDir(): string
    {
        return getenv('SKEIN_STD_CACHE_DIR') ?: (getenv('HOME') ?: sys_get_temp_dir()) . '/.cache/skein-std';
    }

    /**
     * Bytes made from the tensor $name by $make, kept in the cache directory (from 4 KB) under the checkpoint file, the tensor, $kind and the
     * tensor's variant(): what reordered() made of it. $stored: made from the file's tensor as it is stored (stored()), whatever its order; the key
     * leaves the variant out (ternary round 5: the zero points of a reordered 4-bit layer are repacked from the file's and reordered in the graph;
     * under the order's key a cache directory of round 3 held them reordered already, and they were reordered twice).
     */
    public function derived(string $name, string $kind, int $bytes, callable $make, bool $stored = false): Buffer
    {
        $dir = $this->cacheDir;
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
        // kept from 4 KB up: the zero points of a 4-bit layer are under 1 MB, and repacking them for every layer took 80% of building a 27B graph (17 s)
        if ($bytes < 4096 || (!is_dir($dir) && !@mkdir($dir, 0777, true) && !is_dir($dir))) {
            return $make()->readOnly();
        }
        $file = $dir . '/' . sha1(implode("\0", [realpath($e['file']), filesize($e['file']), filemtime($e['file']), $e['offset'], $name, $kind . (isset($e['variant']) && !$stored ? '|' . $e['variant'] : '')])) . '.bin';
        if (!is_file($file) || filesize($file) !== $bytes) {
            $buf = $make();
            $tmp = $file . '.' . getmypid() . '.tmp';
            $fh = fopen($tmp, 'wb');
            $buf->writeTo($fh);
            fclose($fh);
            unset($buf);
            rename($tmp, $file);
        }
        return Buffer::fromFile($file);
    }

    /**
     * One row of a 2-D (or higher) tensor as a small host tensor of shape [cols...]: read from the file at the row's offset, so an embedding table of gigabytes is not touched except for the
     * pages of that row.
     */
    public function row(string $name, int $row): Tensor
    {
        return $this->rows($name, [$row], array_slice($this->entries[$name]['shape'] ?? [0, 0], 1));
    }

    /** rows($name, [i, j, ...]): those rows as one host tensor [n, cols...] (or of $shape: as many elements), a block-quantised table's rows dequantised to Float32 in one go */
    public function rows(string $name, array $rows, ?array $shape = null): Tensor
    {
        $e = $this->entries[$name] ?? throw new \OutOfBoundsException("No tensor '$name' in {$this->path}");
        if (isset($e['reorder'])) {   /* reordered(): its rows of the reordered copy */
            $idx = Buffer::fromString(pack('q*', ...$rows))->view(DType::Int64, [count($rows)]);
            $v = \Skein\internal\reference()->compute(new \Skein\Graph(['r' => new Take($this->get($name), $idx, 0)]))[0];
            return $shape === null ? $v : (new Contiguous(new Reshape($v, $shape)))->compute();
        }
        if (isset($e['layout'])) {   /* a quantised layout: its rows of the Expression */
            $idx = Buffer::fromString(pack('q*', ...$rows))->view(DType::Int64, [count($rows)]);
            $v = \Skein\internal\reference()->compute(new \Skein\Graph(['r' => new Cast(new Take($this->quantized($name), $idx, 0), DType::Float32)]))[0];
            return $shape === null ? $v : (new Contiguous(new Reshape($v, $shape)))->compute();
        }
        $bytes = intdiv($e['length'], $e['shape'][0]);
        $fh = fopen($e['file'], 'rb');
        $data = '';
        foreach ($rows as $row) {
            if (count($e['shape']) < 2 || $row < 0 || $row >= $e['shape'][0]) {
                fclose($fh);
                throw new \OutOfRangeException("Row $row of '$name' (shape " . json_encode($e['shape']) . ')');
            }
            fseek($fh, $e['offset'] + $row * $bytes);
            $data .= (string)fread($fh, $bytes);
        }
        fclose($fh);
        $out = $shape ?? [count($rows), ...array_slice($e['shape'], 1)];
        if (isset($e['quant'])) {   /* the rows' blocks, dequantised to Float32 on the host (no graph: a decode step looks up a row) */
            return \Skein\dequantize_blocks(Buffer::fromString($data)->view(DType::UInt8, [strlen($data)]), $e['quant'], $out);
        }
        return Buffer::fromString($data)->view($e['dtype'], $out);
    }

    /** the names that start with $prefix, with the prefix removed */
    public function under(string $prefix): array
    {
        $out = [];
        foreach ($this->entries as $n => $_) {
            if (str_starts_with($n, $prefix)) {
                $out[] = substr($n, strlen($prefix));
            }
        }
        return $out;
    }
}
