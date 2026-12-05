<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Attention, BroadcastTo, Concat, Gelu, Graph, Input, LayerNorm, MatMul, Permute, Reshape, RopeTables, Slice, Sum, Take};
use Skein\vision\Image;

/**
 * The vision tower of Qwen3-VL and Qwen3.5 (model.visual.* of a Qwen3_5ForConditionalGeneration checkpoint): a ViT over patches of 16 x 16 pixels and
 * 2 frames (an image is its frame twice), a learned position table bilinearly interpolated to the patch grid plus a 2-d rotary embedding (the row
 * and the column of a patch, each on half of the rotated features), bidirectional attention among the patches of one image, LayerNorm and a GELU
 * MLP per block; the merger concatenates each 2 x 2 block of patches and projects them to the language model's width: one embedding per block,
 * which takes the place of one <|image_pad|> token of the prompt (prompt()).
 *
 * The positions of the image's tokens in the language model are three-dimensional (M-RoPE: time, row, column; Qwen3_5::decoder()'s rope_positions):
 * prompt() computes them, and the Generator prefills the prompt up to the last image with them (Generator::generate() with a MultimodalPrompt).
 *
 * preprocess() is transformers' Qwen2VLImageProcessor: the image resized (antialiased bicubic) so both sides are multiples of 32 and its pixels
 * within min_pixels .. max_pixels (preprocessor_config.json's size; the constructor's $maxPixels lowers the maximum), scaled to -1 .. 1, and cut
 * into patches in the merger's block order. The encoder computes in Float32; the weights are held in $dtype (Float16 by default: the speed of llama.cpp's F16 mmproj, and its rounding: its matrix products take the activations to Float16 too;
 * Float32 for the closest match to transformers in Float32).
 */
final class QwenVision
{
    public readonly array $config;
    public readonly int $minPixels;
    public readonly int $maxPixels;
    /** @var array{image: int, start: int, end: int} the token ids of <|image_pad|>, <|vision_start|>, <|vision_end|> */
    public readonly array $tokens;
    private array $graphs = [];
    private readonly array $mean;
    private readonly array $std;

    /**
     * @param string|\Skein\safetensors\Weights $source a model directory (config.json with a vision_config, safetensors with model.visual.*), its
     *        Weights (then $config is the directory's config.json, decoded), or llama.cpp's mmproj GGUF file of the model (projector type qwen3vl_merger;
     *        then $tokenizer, the language model's, gives the image token ids, or $config's image_token_id, vision_start_token_id, vision_end_token_id)
     */
    public function __construct(string|\Skein\safetensors\Weights $source, ?array $config = null, public readonly DType $dtype = DType::Float16,
        ?int $maxPixels = null, private readonly string $prefix = 'model.visual.', private readonly ?\Skein\Project $project = null, ?\Skein\tokenizers\Tokenizer $tokenizer = null)
    {
        $gguf = is_string($source) && is_file($source) && str_ends_with(strtolower($source), '.gguf');
        $dir = is_string($source) ? $source : dirname($source->path);
        $this->weights = $gguf ? new \Skein\gguf\Weights($source) : (is_string($source) ? new \Skein\safetensors\Weights($source) : $source);
        if ($gguf) {   // llama.cpp's mmproj file: the configuration from its metadata, the token ids from the language model's tokenizer
            $md = $this->weights->file->metadata;
            if (($md['clip.projector_type'] ?? '') !== 'qwen3vl_merger') throw new \RuntimeException("$source: the projector type '" . ($md['clip.projector_type'] ?? '') . "' is not Qwen3-VL's (qwen3vl_merger)");
            $config = ($config ?? []) + ['vision_config' => ['depth' => $md['clip.vision.block_count'], 'hidden_size' => $md['clip.vision.embedding_length'], 'intermediate_size' => $md['clip.vision.feed_forward_length'],
                'num_heads' => $md['clip.vision.attention.head_count'], 'patch_size' => $md['clip.vision.patch_size'], 'temporal_patch_size' => 2, 'in_channels' => 3,
                'spatial_merge_size' => $md['clip.vision.spatial_merge_size'], 'out_hidden_size' => $md['clip.vision.projection_dim'],
                'num_position_embeddings' => $this->weights->shape($prefix . 'pos_embed.weight')[0], 'hidden_act' => 'gelu_pytorch_tanh',
                'deepstack_visual_indexes' => ($md['clip.vision.is_deepstack_layers'] ?? false) && array_filter((array)$md['clip.vision.is_deepstack_layers']) ? [1] : []]];
            $pp = ['image_mean' => (array)($md['clip.vision.image_mean'] ?? [0.5]), 'image_std' => (array)($md['clip.vision.image_std'] ?? [0.5])];
            if (count($pp['image_mean']) === 1) $pp['image_mean'] = array_fill(0, 3, $pp['image_mean'][0]);
            if (count($pp['image_std']) === 1) $pp['image_std'] = array_fill(0, 3, $pp['image_std'][0]);
            $pp['size'] = ['shortest_edge' => 65536, 'longest_edge' => 16777216];   // (Qwen3.5's preprocessor_config.json)
            if (!isset($config['image_token_id'])) {
                if ($tokenizer === null) throw new \InvalidArgumentException('An mmproj file has no token ids: give the language model\'s tokenizer (Skein\tokenizers\load() of its GGUF)');
                $config += ['image_token_id' => $tokenizer->id('<|image_pad|>'), 'vision_start_token_id' => $tokenizer->id('<|vision_start|>'), 'vision_end_token_id' => $tokenizer->id('<|vision_end|>')];
            }
        }
        $config ??= json_decode(file_get_contents("$dir/config.json"), true, 512, JSON_THROW_ON_ERROR);
        $this->config = $config['vision_config'] ?? throw new \RuntimeException("$dir: the configuration has no vision_config (a text-only checkpoint)");
        if (!$this->weights->has($prefix . 'patch_embed.proj.weight')) throw new \RuntimeException("$dir: no vision tower ({$prefix}patch_embed.proj.weight) in the weights");
        if ($this->config['deepstack_visual_indexes'] ?? []) throw new \RuntimeException('Qwen3-VL\'s deepstack features (deepstack_visual_indexes) are not implemented');
        $this->tokens = ['image' => (int)$config['image_token_id'], 'start' => (int)$config['vision_start_token_id'], 'end' => (int)$config['vision_end_token_id']];
        $pp ??= is_file("$dir/preprocessor_config.json") ? json_decode(file_get_contents("$dir/preprocessor_config.json"), true) : [];
        $this->minPixels = (int)($pp['size']['shortest_edge'] ?? $pp['min_pixels'] ?? 56 * 56);
        $this->maxPixels = min((int)($pp['size']['longest_edge'] ?? $pp['max_pixels'] ?? 28 * 28 * 1280), $maxPixels ?? PHP_INT_MAX);
        $this->mean = $pp['image_mean'] ?? [0.5, 0.5, 0.5];
        $this->std = $pp['image_std'] ?? [0.5, 0.5, 0.5];
    }

    public readonly \Skein\safetensors\Weights $weights;

    private function c(string $k): int
    {
        return (int)$this->config[$k];
    }

    /** the resized height and width of an image (transformers' smart_resize): multiples of patch x merge, the pixels within the bounds, the aspect kept */
    public function size(int $height, int $width): array
    {
        $f = $this->c('patch_size') * $this->c('spatial_merge_size');
        if (max($height, $width) / min($height, $width) > 200) throw new \ValueError("An image's sides are at most 200 to 1, not $width x $height");
        $h = max($f, (int)round($height / $f) * $f);
        $w = max($f, (int)round($width / $f) * $f);
        if ($h * $w > $this->maxPixels) {
            $beta = sqrt($height * $width / $this->maxPixels);
            $h = max($f, (int)floor($height / $beta / $f) * $f);
            $w = max($f, (int)floor($width / $beta / $f) * $f);
        } elseif ($h * $w < $this->minPixels) {
            $beta = sqrt($this->minPixels / ($height * $width));
            $h = (int)ceil($height * $beta / $f) * $f;
            $w = (int)ceil($width * $beta / $f) * $f;
        }
        return [$h, $w];
    }

    /**
     * The patches of an image: [N, 3 * 2 * 16 * 16] Float32 (transformers' pixel_values: channel, frame, row, column per patch, the patches in the
     * merger's 2 x 2 block order) and the grid [frames, rows, columns] of patches.
     * @return array{Tensor, array{int, int, int}}
     */
    public function preprocess(Image $image): array
    {
        [$h, $w] = $this->size($image->height, $image->width);
        $p = $this->c('patch_size'); $m = $this->c('spatial_merge_size'); $tp = $this->c('temporal_patch_size');
        [$gh, $gw] = [intdiv($h, $p), intdiv($w, $p)];
        $key = "pre,$image->height,$image->width,$h,$w";
        $g = $this->graphs[$key] ??= (function () use ($image, $h, $w, $p, $m, $tp, $gh, $gw) {
            $x = Image::resized(new \Skein\Cast(new Input('x', DType::UInt8, [$image->height, $image->width, 3]), DType::Float32), $h, $w);
            $scale = $shift = [];
            foreach ([0, 1, 2] as $c) { $scale[] = 1 / (255 * $this->std[$c]); $shift[] = -$this->mean[$c] / $this->std[$c]; }
            $x = $x * Tensor::fromArray($scale, DType::Float32) + Tensor::fromArray($shift, DType::Float32);   // (x / 255 - mean) / std
            $x = new Permute(new Reshape($x, [$h * $w, 3]), [1, 0]);                                // [3, (y, x)]
            $x = new Permute(new Reshape($x, [3 * $gh, $p, $gw, $p]), [0, 2, 1, 3]);                // [(c, gy), gx, py, px]
            $x = new Reshape($x, [3, $gh * $gw, $p * $p]);                                          // [3, (gy, gx), (py, px)]
            $x = new Permute($x, [1, 0, 2]);                                                        // [patches row-major, 3, p*p]
            $order = [];
            for ($by = 0; $by < intdiv($gh, $m); $by++) for ($bx = 0; $bx < intdiv($gw, $m); $bx++) for ($my = 0; $my < $m; $my++) for ($mx = 0; $mx < $m; $mx++) {
                $order[] = ($by * $m + $my) * $gw + $bx * $m + $mx;
            }
            $x = new Take($x, Tensor::fromArray($order, DType::Int64), 0);
            $x = new BroadcastTo(new Reshape($x, [$gh * $gw, 3, 1, $p * $p]), [$gh * $gw, 3, $tp, $p * $p]);   // (an image: the same frame $tp times)
            return new Graph(['patches' => new Reshape($x, [$gh * $gw, 3 * $tp * $p * $p])]);
        })();
        [$patches] = $this->run($g, ['x' => $image->pixels]);
        return [$patches, [1, $gh, $gw]];
    }

    /** the number of the language model's tokens an image of that grid takes */
    public function tokenCount(array $grid): int
    {
        return intdiv($grid[0] * $grid[1] * $grid[2], $this->c('spatial_merge_size') ** 2);
    }

    /** the embeddings of an image ([tokens, out_hidden_size] Float32: tokenCount() rows), from an Image or from preprocess()'s patches and grid */
    public function encode(Image|Tensor $image, ?array $grid = null): Tensor
    {
        if ($image instanceof Image) [$image, $grid] = $this->preprocess($image);
        if ($grid === null) throw new \ValueError('encode(): the patches need their grid [frames, rows, columns]');
        [$t, $gh, $gw] = $grid;
        $n = $t * $gh * $gw;
        $m = $this->c('spatial_merge_size');
        // the position table interpolated bilinearly to the grid (transformers' get_vision_bilinear_indices_and_weights), and the rotary positions (row, column), both in the block order
        $side = (int)sqrt($this->c('num_position_embeddings'));
        $idx = [[], [], [], []]; $wt = [[], [], [], []]; $hw = [];
        $lin = static fn(int $k, int $steps): float => $steps === 1 ? 0.0 : $k * ($side - 1) / ($steps - 1);
        for ($f = 0; $f < $t; $f++)
        for ($by = 0; $by < intdiv($gh, $m); $by++) for ($bx = 0; $bx < intdiv($gw, $m); $bx++) for ($my = 0; $my < $m; $my++) for ($mx = 0; $mx < $m; $mx++) {
            $y = $by * $m + $my; $x = $bx * $m + $mx;
            $hy = $lin($y, $gh); $wx = $lin($x, $gw);
            $y0 = (int)$hy; $x0 = (int)$wx; $y1 = min($y0 + 1, $side - 1); $x1 = min($x0 + 1, $side - 1);
            $fy = $hy - $y0; $fx = $wx - $x0;
            foreach ([[$y0, $x0, (1 - $fy) * (1 - $fx)], [$y0, $x1, (1 - $fy) * $fx], [$y1, $x0, $fy * (1 - $fx)], [$y1, $x1, $fy * $fx]] as $c => [$cy, $cx, $cw]) {
                $idx[$c][] = $cy * $side + $cx; $wt[$c][] = $cw;
            }
            $hw[] = $y; $hw[] = $x;
        }
        $in = [
            'patches' => $image,
            'pos_index' => Buffer::fromString(pack('q*', ...array_merge(...$idx)))->view(DType::Int64, [4, $n]),
            'pos_weight' => Buffer::fromString(pack('g*', ...array_merge(...$wt)))->view(DType::Float32, [4, $n]),
            'rope_hw' => Buffer::fromString(pack('q*', ...$hw))->view(DType::Int64, [$n, 2]),
        ];
        [$e] = $this->run($this->graphs["enc,$n"] ??= $this->graph($n), $in);
        return $e;
    }

    private function run(Graph $g, array $in): array
    {
        $r = $this->project ? $this->project->compute($g, $in) : $g->compute($in);
        return array_map(fn(Tensor $t) => $t->buffer->isHostAccessible() ? $t : $t->to(\Buffers\CpuDevice::get()), $r);
    }

    private function w(string $name): Tensor|\Skein\Expression
    {
        return $this->weights->converted($this->prefix . $name, $this->dtype);
    }

    private function linear(\Skein\Expression|Tensor $x, string $name): \Skein\Expression
    {
        return new MatMul($x, new Permute($this->w("$name.weight"), [1, 0])) + $this->w("$name.bias");
    }

    private function layerNorm(\Skein\Expression|Tensor $x, string $name): \Skein\Expression
    {
        return new LayerNorm($x, $this->weights->converted($this->prefix . "$name.weight", DType::Float32), $this->weights->converted($this->prefix . "$name.bias", DType::Float32), 1e-6);
    }

    /** the encoder for one image of $n patches: patches, pos_index, pos_weight, rope_hw in; the embeddings out */
    public function graph(int $n): Graph
    {
        $hid = $this->c('hidden_size'); $heads = $this->c('num_heads'); $d = intdiv($hid, $heads);
        $patches = new Input('patches', DType::Float32, [$n, $this->c('in_channels') * $this->c('temporal_patch_size') * $this->c('patch_size') ** 2]);
        $pw = $this->w('patch_embed.proj.weight');
        if ($this->weights->has($this->prefix . 'patch_embed.proj.weight.1')) {   // (an mmproj file: the two frames' kernels apart, [hid, C, P, P] each)
            $kk = [$hid, $this->c('in_channels'), 1, $this->c('patch_size') ** 2];
            $pw = new Concat([new Reshape($pw, $kk), new Reshape($this->w('patch_embed.proj.weight.1'), $kk)], 2);
        }
        $x = new MatMul($patches, new Permute(new Reshape($pw, [$hid, -1]), [1, 0])) + $this->w('patch_embed.proj.bias');   // the 3-d convolution of stride = kernel: a product per patch
        $pos = new Take($this->w('pos_embed.weight'), new Input('pos_index', DType::Int64, [4, $n]), 0);                          // [4, n, hid]
        $x = $x + new Sum($pos * new Reshape(new Input('pos_weight', DType::Float32, [4, $n]), [4, $n, 1]), 0);
        // the rotary tables: d / 4 frequencies of 1 / 10000^(2i / (d / 2)) per axis, the row's then the column's, twice (rotate half over all d features)
        $q4 = intdiv($d, 4);
        $inv = []; for ($i = 0; $i < $q4; $i++) $inv[] = 1.0 / 10000 ** (2 * $i / ($d / 2));
        $ang = new Reshape(new Reshape(new \Skein\Cast(new Input('rope_hw', DType::Int64, [$n, 2]), DType::Float32), [$n, 2, 1]) * Tensor::fromArray($inv, DType::Float32), [$n, 2 * $q4]);
        $ang = new Concat([$ang, $ang], -1);
        [$cos, $sin] = [new \Skein\Cos($ang), new \Skein\Sin($ang)];
        for ($l = 0; $l < $this->c('depth'); $l++) {
            $p = "blocks.$l.";
            $qkv = new Reshape($this->linear($this->layerNorm($x, $p . 'norm1'), $p . 'attn.qkv'), [$n, 3, $heads, $d]);
            $part = fn(int $i) => new Permute(new Reshape(new Slice($qkv, [[null, null], [$i, $i + 1], [null, null], [null, null]]), [1, $n, $heads, $d]), [0, 2, 1, 3]);   // [1, H, n, d]
            $a = new Attention(new RopeTables($part(0), $cos, $sin), new RopeTables($part(1), $cos, $sin), $part(2));
            $x = $x + $this->linear(new Reshape(new Permute($a, [0, 2, 1, 3]), [$n, $hid]), $p . 'attn.proj');
            $h = $this->linear($this->layerNorm($x, $p . 'norm2'), $p . 'mlp.linear_fc1');
            $h = new Gelu($h, approximate: ($this->config['hidden_act'] ?? 'gelu_pytorch_tanh') === 'gelu_pytorch_tanh');
            $x = $x + $this->linear($h, $p . 'mlp.linear_fc2');
        }
        $m2 = $this->c('spatial_merge_size') ** 2;
        $y = new Reshape($this->layerNorm($x, 'merger.norm'), [intdiv($n, $m2), $m2 * $hid]);
        $y = $this->linear(new Gelu($this->linear($y, 'merger.linear_fc1')), 'merger.linear_fc2');
        return new Graph(['embeds' => $y]);
    }

    /**
     * A prompt with images: $tokens hold one <|image_pad|> per image (between <|vision_start|> and <|vision_end|>, as the chat template writes it),
     * which becomes as many as the image's embeddings (tokenCount()). The result goes to Generator::generate().
     * @param list<int> $tokens
     * @param list<Image|array{Tensor, array{int, int, int}}> $images in order, Images or preprocess()'s patches and grid
     */
    public function prompt(array $tokens, array $images): MultimodalPrompt
    {
        $pads = array_keys($tokens, $this->tokens['image'], true);
        if (count($pads) !== count($images)) throw new \ValueError(sprintf('The prompt has %d <|image_pad|> tokens and %d images were given', count($pads), count($images)));
        $ids = []; $segments = []; $pos = [[], [], []]; $p = 0; $from = 0;
        $m = $this->c('spatial_merge_size');
        foreach ($images as $k => $img) {
            [$patches, $grid] = $img instanceof Image ? $this->preprocess($img) : $img;
            foreach (array_slice($tokens, $from, $pads[$k] - $from) as $id) { $ids[] = $id; $pos[0][] = $pos[1][] = $pos[2][] = $p++; }
            [$t, $gh, $gw] = [$grid[0], intdiv($grid[1], $m), intdiv($grid[2], $m)];
            $segments[] = [count($ids), $this->encode($patches, $grid)];
            for ($f = 0; $f < $t; $f++) for ($y = 0; $y < $gh; $y++) for ($x = 0; $x < $gw; $x++) {
                $ids[] = $this->tokens['image']; $pos[0][] = $p + $f; $pos[1][] = $p + $y; $pos[2][] = $p + $x;
            }
            $p += max($gh, $gw);   // (transformers' get_rope_index: the text after an image goes on from its largest side)
            $from = $pads[$k] + 1;
        }
        foreach (array_slice($tokens, $from) as $id) { $ids[] = $id; $pos[0][] = $pos[1][] = $pos[2][] = $p++; }
        return new MultimodalPrompt($ids, $segments, $pos);
    }
}
