<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Attention, Cast, Concat, Contiguous, Cos, Expression, Gelu, Graph, Input, LayerNorm, MatMul, Permute, Reshape, Sigmoid, Silu, Sin, Slice, Sqrt, Take};
use Skein\safetensors\Weights;
use Skein\tokenizers\ClipTokenizer;
use Skein\nn\functional\{Conv2d, GroupNorm, UpsampleNearest2d};

/**
 * A Stable Diffusion 1.x pipeline from a diffusers checkpoint folder (model_index.json; text_encoder/, tokenizer/, unet/, vae/, scheduler/ with
 * safetensors weights): CLIP's text encoder (transformers' CLIPTextModel, its last hidden state), the UNet (diffusers' UNet2DConditionModel with
 * CrossAttnDownBlock2D / DownBlock2D / CrossAttnUpBlock2D / UpBlock2D blocks, the mid block optional: SD 1.5, and distilled ones such as BK-SDM
 * that drop blocks), the VAE's decoder (AutoencoderKL) and DDIM sampling (diffusers' DDIMScheduler, eta 0, "leading" timesteps) with
 * classifier-free guidance. Each model is a graph of its own (graphs()): run them in a Project to share one GPU's memory.
 *
 * $dtype: the dtype the weights of two and more dimensions are held in (a checkpoint's other dtype converted once, Weights::converted()); the
 * activations are Float32 whatever it is: the convolutions and products read the narrow weights as they are (Float16: half the device memory).
 *
 * A Stable Diffusion XL folder (unet/config.json: addition_embed_type "text_time") loads too, its fp16 files where it has only those: its UNet's
 * noise prediction (noiseGraph(): two more inputs, the pooled text embedding and the six time ids) and its VAE (vaeGraph()). Its two text
 * encoders and its sampler are not here yet: generate() is Stable Diffusion 1.x's.
 */
final class StableDiffusion
{
    public readonly ClipTokenizer $tokenizer;
    private Weights $te, $un, $va;
    private array $teConfig, $unConfig, $vaConfig, $scheduler;

    /** the graphs added to the project (each once: under the model's name, rank and settings) */
    private \WeakMap $added;

    /**
     * $project: the model's runtime (null: the default project): its graphs run there under $name ('<name>.text', '.unet', '.vae'; default
     * 'stable-diffusion'), $rank, and $settings (Project::add()'s named arguments: devices, backend, options, prefer, matmulPrecision ...).
     */
    public function __construct(public readonly string $dir, private ?\Skein\Project $project = null, private ?string $name = null, private string $rank = 'normal',
        private array $settings = [], public readonly DType $dtype = DType::Float32)
    {
        $this->added = new \WeakMap();
        $read = fn(string $f) => json_decode(file_get_contents("$dir/$f"), true, 512, JSON_THROW_ON_ERROR);
        $this->teConfig = $read('text_encoder/config.json');
        $this->unConfig = $read('unet/config.json');
        $this->vaConfig = $read('vae/config.json');
        $this->scheduler = $read('scheduler/scheduler_config.json');
        $file = function (string $sub) use ($dir) {
            foreach (['model.safetensors', 'diffusion_pytorch_model.safetensors', 'model.fp16.safetensors', 'diffusion_pytorch_model.fp16.safetensors'] as $f) if (is_file("$dir/$sub/$f")) return "$dir/$sub/$f";
            throw new \RuntimeException("StableDiffusion: no safetensors file in $dir/$sub");
        };
        $this->te = new Weights($file('text_encoder'));
        $this->un = new Weights($file('unet'));
        $this->va = new Weights($file('vae'));
        $this->tokenizer = new ClipTokenizer("$dir/tokenizer");
    }

    /**
     * The three graphs for images of $height x $width, each over a batch (a symbolic first dimension named batch: calls from fibers coalesce,
     * Project::compute()'s dynamic batching): 'text' (tokens Int64 [B, 77], a prompt per row -> 'hidden' [B, 77, 768]), 'unet' (one DDIM step
     * with classifier-free guidance per row: the latents x [B, 4, h, w], hidden [B, 2, 77, 768] (each row's unconditioned prompt, then its
     * prompt), t, the cumulative alphas at t and at the step before, guidance (Float32 [B]: each row its own step, prompt and guidance) -> 'x'
     * at the step before) and 'vae' (the latent [1, 4, h, w] -> 'image' [1, 3, H, W], -1 .. 1).
     */
    public function graphs(int $height = 512, int $width = 512): array
    {
        [$h, $w] = [intdiv($height, 8), intdiv($width, 8)];
        $tokens = new Input('tokens', DType::Int64, ['batch', 77]);
        $text = new Graph(['hidden' => $this->textEncoder($tokens)]);
        $x = new Input('x', DType::Float32, ['batch', 4, $h, $w]);
        $d = (int)$this->teConfig['hidden_size'];
        $ctx = new Input('hidden', DType::Float32, ['batch', 2, 77, $d]);
        $s = fn(string $n) => new Input($n, DType::Float32, ['batch']);
        [$t, $at, $aPrev, $guide] = [$s('t'), $s('alpha'), $s('alpha_prev'), $s('guidance')];
        $b = $x->shape[0];
        $col = fn(Expression $v) => new Reshape($v, [$b, 1, 1, 1]);   /* (a value per row against [B, 4, h, w]) */
        /* the pair of each row: the UNet on the unconditioned prompt and on the prompt (two passes of B rows: the rows stay apart) */
        $half = fn(int $k) => new Reshape(new Slice($ctx, [[null, null], [$k, $k + 1]]), [$b, 77, $d]);
        $eu = $this->unet($x, $t, $half(0));
        $ec = $this->unet($x, $t, $half(1));
        $e = $eu + $col($guide) * ($ec - $eu);
        $x0 = ($x - new Sqrt(1.0 - $col($at)) * $e) / new Sqrt($col($at));
        $unet = new Graph(['x' => new Sqrt($col($aPrev)) * $x0 + new Sqrt(1.0 - $col($aPrev)) * $e]);
        return ['text' => $text, 'unet' => $unet, 'vae' => $this->vaeGraph($height, $width)];
    }

    /** the VAE's decoder alone: the latent 'x' [1, 4, H/8, W/8] (as the sampler leaves it: divided by the scaling factor here) -> 'image' [1, 3, H, W], -1 .. 1 */
    public function vaeGraph(int $height = 512, int $width = 512): Graph
    {
        $z = new Input('x', DType::Float32, [1, (int)($this->vaConfig['latent_channels'] ?? 4), intdiv($height, 8), intdiv($width, 8)]);
        return new Graph(['image' => $this->decoder($z * (1.0 / (float)($this->vaConfig['scaling_factor'] ?? 0.18215)))]);
    }

    /**
     * The UNet's noise prediction alone: x [B, 4, h, w], t Float32 [B], hidden [B, 77, D] (D the UNet's cross_attention_dim) -> 'noise'
     * [B, 4, h, w] (another sampler's step). Stable Diffusion XL: also text_embeds [B, 1280] (the second text encoder's pooled, projected
     * embedding) and time_ids [B, 6] (Float32: the original size, the crop's top left, the target size)
     */
    public function noiseGraph(int $height = 512, int $width = 512): Graph
    {
        [$h, $w] = [intdiv($height, 8), intdiv($width, 8)];
        $c = $this->unConfig;
        $xl = ($c['addition_embed_type'] ?? null) === 'text_time';
        $pooled = $xl ? (int)$c['projection_class_embeddings_input_dim'] - 6 * (int)$c['addition_time_embed_dim'] : 0;
        return new Graph(['noise' => $this->unet(new Input('x', DType::Float32, ['batch', (int)($c['in_channels'] ?? 4), $h, $w]), new Input('t', DType::Float32, ['batch']),
            new Input('hidden', DType::Float32, ['batch', 77, (int)($c['cross_attention_dim'] ?? $this->teConfig['hidden_size'])]),
            $xl ? new Input('text_embeds', DType::Float32, ['batch', $pooled]) : null, $xl ? new Input('time_ids', DType::Float32, ['batch', 6]) : null)]);
    }

    /** a weight as the graphs hold it: of two and more dimensions in $this->dtype (converted once), the others as the checkpoint has them */
    private function weight(Weights $ws, string $name): Tensor|Expression
    {
        return count($ws->shape($name)) >= 2 ? $ws->converted($name, $this->dtype) : $ws->get($name);
    }

    /** the DDIM timesteps for $steps steps and the cumulative alphas: [list of [t, alpha_t, alpha_prev]] (diffusers' DDIMScheduler: "leading" spacing, steps_offset, set_alpha_to_one) */
    public function schedule(int $steps): array
    {
        $c = $this->scheduler;
        $n = (int)($c['num_train_timesteps'] ?? 1000);
        [$b0, $b1] = [(float)($c['beta_start'] ?? 0.00085), (float)($c['beta_end'] ?? 0.012)];
        $ac = []; $p = 1.0;
        for ($i = 0; $i < $n; $i++) {
            $beta = ($c['beta_schedule'] ?? 'scaled_linear') === 'scaled_linear' ? (\sqrt($b0) + (\sqrt($b1) - \sqrt($b0)) * $i / ($n - 1)) ** 2 : $b0 + ($b1 - $b0) * $i / ($n - 1);
            $p *= 1.0 - $beta;
            $ac[$i] = $p;
        }
        $final = ($c['set_alpha_to_one'] ?? true) ? 1.0 : $ac[0];
        $ratio = intdiv($n, $steps);
        $out = [];
        for ($k = $steps - 1; $k >= 0; $k--) {
            $t = $k * $ratio + (int)($c['steps_offset'] ?? 0);
            $prev = $t - $ratio;
            $out[] = [$t, $ac[$t], $prev >= 0 ? $ac[$prev] : $final];
        }
        return $out;
    }

    /**
     * An image for $prompt: [1, 3, H, W] Float32 (-1 .. 1). $latents: the starting noise [1, 4, H/8, W/8] (null: drawn from $seed with PHP's
     * Mt19937 and Box-Muller: not torch's numbers); $graphs: graphs() made before (kept compiled between images); they run in the model's project
     * (the constructor's). Fibers generating with the same graphs at once share their runs: their text encodings
     * and their denoising steps coalesce into batches (Skein\\setup_async(); rows at different steps, prompts, guidance and step counts alike)
     */
    public function generate(string $prompt, int $steps = 25, float $guidance = 7.5, ?Tensor $latents = null, int $seed = 0, int $height = 512, int $width = 512,
        ?array $graphs = null, string $negative = ''): Tensor
    {
        $g = $graphs ?? $this->graphs($height, $width);
        $p = $this->project ?? \Skein\Project::default();
        foreach ($g as $n => $x) if (!isset($this->added[$x])) {
            $p->add($x, ...['name' => ($this->name ?? 'stable-diffusion') . ".$n", 'rank' => $this->rank] + $this->settings);
            $this->added[$x] = true;
        }
        $ids = array_merge($this->tokenizer->encode($negative), $this->tokenizer->encode($prompt));
        $hidden = $p->compute($g['text'], ['tokens' => Buffer::fromString(pack('q*', ...$ids))->view(DType::Int64, [2, 77])])[0];
        $hidden = $hidden->buffer->device->hostAccessible ? $hidden : $hidden->to(\Buffers\CpuDevice::get());
        $hidden = Buffer::fromString((new Contiguous($hidden))->getTensor()->buffer->toString())->view($hidden->dtype, [1, ...$hidden->shape->toArray()]);   /* (one row: its pair) */
        // (issue #19) the encoder's result in the dtype the device computed it in (ggml-cuda under speed: Float16), the UNet's input Float32
        if ($hidden->dtype !== DType::Float32) $hidden = \Skein\internal\reference()->compute(new Graph(['h' => new Cast($hidden, DType::Float32)]))[0];
        $x = $latents ?? self::noise([1, 4, intdiv($height, 8), intdiv($width, 8)], $seed);
        $f = fn(float $v) => Buffer::fromString(pack('g', $v))->view(DType::Float32, [1]);
        foreach ($this->schedule($steps) as [$t, $at, $ap]) {
            $x = $p->compute($g['unet'], ['x' => $x, 'hidden' => $hidden, 't' => $f($t), 'alpha' => $f($at), 'alpha_prev' => $f($ap), 'guidance' => $f($guidance)])[0];
        }
        return $p->compute($g['vae'], ['x' => $x])[0];
    }

    /** standard normal noise of $shape from $seed (Mt19937, Box-Muller) */
    public static function noise(array $shape, int $seed): Tensor
    {
        mt_srand($seed);
        $n = (int)array_product($shape);
        $v = [];
        while (count($v) < $n) {
            $u1 = (mt_rand() + 1) / (mt_getrandmax() + 2); $u2 = mt_rand() / mt_getrandmax();
            $r = \sqrt(-2.0 * \log($u1));
            $v[] = $r * \cos(2 * M_PI * $u2); $v[] = $r * \sin(2 * M_PI * $u2);
        }
        return Buffer::fromString(pack('g*', ...array_slice($v, 0, $n)))->view(DType::Float32, $shape);
    }

    /** a [1, 3, H, W] image (-1 .. 1) as a PNG file */
    public static function savePng(Tensor $image, string $path): void
    {
        $t = $image->buffer->device->hostAccessible ? $image : $image->to(\Buffers\CpuDevice::get());
        [, $c, $h, $w] = $t->shape->toArray();
        $v = unpack('g*', $t->buffer->toString());
        $raw = '';
        for ($y = 0; $y < $h; $y++) {
            $raw .= "\0";
            for ($x = 0; $x < $w; $x++) for ($k = 0; $k < 3; $k++) $raw .= chr((int)round((max(-1.0, min(1.0, $v[1 + ($k * $h + $y) * $w + $x])) + 1.0) * 127.5));
        }
        $chunk = fn(string $type, string $data) => pack('N', strlen($data)) . $type . $data . pack('N', crc32($type . $data));
        file_put_contents($path, "\x89PNG\r\n\x1a\n" . $chunk('IHDR', pack('NNCCCCC', $w, $h, 8, 2, 0, 0, 0)) . $chunk('IDAT', gzcompress($raw)) . $chunk('IEND', ''));
    }

    /* ---- CLIP's text encoder ---- */

    private function textEncoder(Expression $tokens): Expression
    {
        $c = $this->teConfig;
        $p = 'text_model.';
        $W = fn(string $n) => $this->weight($this->te, $p . $n);
        [$d, $heads, $eps] = [(int)$c['hidden_size'], (int)$c['num_attention_heads'], (float)($c['layer_norm_eps'] ?? 1e-5)];
        [$b, $len] = $tokens->shape->toArray();   /* ($b: the batch, symbolic) */
        $x = new Take($W('embeddings.token_embedding.weight'), $tokens, 0) + new Slice($W('embeddings.position_embedding.weight'), [[0, $len]]);
        $lin = fn(Expression $x, string $n) => new MatMul($x, new Permute($W("$n.weight"), [1, 0])) + $W("$n.bias");
        $split = fn(Expression $y) => new Permute(new Reshape($y, [$b, $len, $heads, intdiv($d, $heads)]), [0, 2, 1, 3]);
        for ($l = 0; $l < (int)$c['num_hidden_layers']; $l++) {
            $q = "encoder.layers.$l.";
            $hN = new LayerNorm($x, $W("{$q}layer_norm1.weight"), $W("{$q}layer_norm1.bias"), $eps);
            $a = new Attention($split($lin($hN, "{$q}self_attn.q_proj")), $split($lin($hN, "{$q}self_attn.k_proj")), $split($lin($hN, "{$q}self_attn.v_proj")), causal: true);
            $x = $x + $lin(new Reshape(new Permute($a, [0, 2, 1, 3]), [$b, $len, $d]), "{$q}self_attn.out_proj");
            $hN = $lin(new LayerNorm($x, $W("{$q}layer_norm2.weight"), $W("{$q}layer_norm2.bias"), $eps), "{$q}mlp.fc1");
            $hN = ($c['hidden_act'] ?? 'quick_gelu') === 'quick_gelu' ? $hN * new Sigmoid($hN * 1.702) : new Gelu($hN);
            $x = $x + $lin($hN, "{$q}mlp.fc2");
        }
        return new LayerNorm($x, $W('final_layer_norm.weight'), $W('final_layer_norm.bias'), $eps);
    }

    /* ---- the UNet ---- */

    private function unet(Expression $x, Expression $t, Expression $ctx, ?Expression $textEmbeds = null, ?Expression $timeIds = null): Expression
    {
        $c = $this->unConfig;
        if ((($c['addition_embed_type'] ?? null) === 'text_time') !== ($textEmbeds !== null)) {
            throw new \LogicException('StableDiffusion: a Stable Diffusion XL UNet takes the pooled text embedding and the time ids (noiseGraph()); its pipeline is not here yet');
        }
        $W = fn(string $n) => $this->weight($this->un, $n);
        $ch = $c['block_out_channels'];
        $groups = (int)($c['norm_num_groups'] ?? 32);
        $eps = (float)($c['norm_eps'] ?? 1e-5);
        $heads = $c['num_attention_heads'] ?? $c['attention_head_dim'] ?? 8;   /* (SD 1.x's configs call the heads attention_head_dim) */
        $nb = count($ch);
        $headsOf = fn(int $i) => is_array($heads) ? (int)$heads[$i] : (int)$heads;
        // the time embedding (diffusers' get_timestep_embedding: flip_sin_to_cos, freq_shift)
        $half = intdiv($ch[0], 2);
        $shift = (float)($c['freq_shift'] ?? 0);
        $freqs = Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(10000.0) * $i / ($half - $shift)), range(0, $half - 1))))->view(DType::Float32, [1, $half]);
        $nb0 = $x->shape[0];   /* (the batch: symbolic) */
        $ang = new Reshape($t, [$nb0, 1]) * $freqs;
        $emb = ($c['flip_sin_to_cos'] ?? true) ? new Concat([new Cos($ang), new Sin($ang)], 1) : new Concat([new Sin($ang), new Cos($ang)], 1);
        $lin = fn(Expression $v, string $n, bool $bias = true) => $bias ? new MatMul($v, new Permute($W("$n.weight"), [1, 0])) + $W("$n.bias") : new MatMul($v, new Permute($W("$n.weight"), [1, 0]));
        $temb = $lin(new Silu($lin($emb, 'time_embedding.linear_1')), 'time_embedding.linear_2');
        if ($textEmbeds !== null) {   /* SDXL: + the embedding of the pooled text embedding next to the six time ids' sinusoidal embeddings */
            $ah = intdiv((int)$c['addition_time_embed_dim'], 2);
            $af = Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(10000.0) * $i / ($ah - $shift)), range(0, $ah - 1))))->view(DType::Float32, [1, 1, $ah]);
            $aa = new Reshape($timeIds, [$nb0, 6, 1]) * $af;
            $ids = new Reshape(($c['flip_sin_to_cos'] ?? true) ? new Concat([new Cos($aa), new Sin($aa)], 2) : new Concat([new Sin($aa), new Cos($aa)], 2), [$nb0, 12 * $ah]);
            $temb = $temb + $lin(new Silu($lin(new Concat([$textEmbeds, $ids], 1), 'add_embedding.linear_1')), 'add_embedding.linear_2');
        }
        $conv = fn(Expression $v, string $n, int $stride = 1) => new Conv2d($v, $W("$n.weight"), $W("$n.bias"), stride: $stride, padding: intdiv($this->un->shape("$n.weight")[2], 2));
        $resnet = function (Expression $v, string $n) use ($W, $conv, $lin, $temb, $groups, $eps, $nb0) {
            $h = $conv(new Silu(new GroupNorm($v, $groups, $W("$n.norm1.weight"), $W("$n.norm1.bias"), $eps)), "$n.conv1");
            $p = $lin(new Silu($temb), "$n.time_emb_proj");
            $h = $h + new Reshape($p, [$p->shape[0], $this->un->shape("$n.time_emb_proj.weight")[0], 1, 1]);
            $h = $conv(new Silu(new GroupNorm($h, $groups, $W("$n.norm2.weight"), $W("$n.norm2.bias"), $eps)), "$n.conv2");
            return ($this->un->has("$n.conv_shortcut.weight") ? $conv($v, "$n.conv_shortcut") : $v) + $h;
        };
        $transformer = function (Expression $v, string $n, int $heads) use ($W, $lin, $conv, $ctx, $groups) {
            [$b, $cc, $hh, $ww] = $v->shape->toArray();
            $res = $v;
            $h = new GroupNorm($v, $groups, $W("$n.norm.weight"), $W("$n.norm.bias"), 1e-6);
            $linearProj = count($this->un->shape("$n.proj_in.weight")) === 2;
            if (!$linearProj) $h = $conv($h, "$n.proj_in");
            $h = new Reshape(new Permute(new Reshape($h, [$b, $cc, $hh * $ww]), [0, 2, 1]), [$b, $hh * $ww, $cc]);
            if ($linearProj) $h = $lin($h, "$n.proj_in");
            $split = fn(Expression $y, int $len) => new Permute(new Reshape($y, [$b, $len, $heads, intdiv($cc, $heads)]), [0, 2, 1, 3]);
            $merge = fn(Expression $a, int $len) => new Reshape(new Permute($a, [0, 2, 1, 3]), [$b, $len, $cc]);
            for ($k = 0; $this->un->has("$n.transformer_blocks.$k.norm1.weight"); $k++) {
                $q = "$n.transformer_blocks.$k.";
                $nrm = fn(Expression $y, string $m) => new LayerNorm($y, $W("$q$m.weight"), $W("$q$m.bias"), 1e-5);
                $s = $nrm($h, 'norm1');
                $a = new Attention($split($lin($s, "{$q}attn1.to_q", false), $hh * $ww), $split($lin($s, "{$q}attn1.to_k", false), $hh * $ww), $split($lin($s, "{$q}attn1.to_v", false), $hh * $ww));
                $h = $h + $lin($merge($a, $hh * $ww), "{$q}attn1.to_out.0");
                $s = $nrm($h, 'norm2');
                $len = $ctx->shape[1];
                $a = new Attention($split($lin($s, "{$q}attn2.to_q", false), $hh * $ww), $split($lin($ctx, "{$q}attn2.to_k", false), $len), $split($lin($ctx, "{$q}attn2.to_v", false), $len));
                $h = $h + $lin($merge($a, $hh * $ww), "{$q}attn2.to_out.0");
                $f = $lin($nrm($h, 'norm3'), "{$q}ff.net.0.proj");   /* GEGLU: the first half times gelu of the second */
                $inner = intdiv($this->un->shape("{$q}ff.net.0.proj.weight")[0], 2);
                $f = new Slice($f, [[null, null], [null, null], [0, $inner]]) * new Gelu(new Slice($f, [[null, null], [null, null], [$inner, 2 * $inner]]));
                $h = $h + $lin($f, "{$q}ff.net.2");
            }
            if ($linearProj) $h = $lin($h, "$n.proj_out");
            $h = new Reshape(new Permute($h, [0, 2, 1]), [$b, $cc, $hh, $ww]);
            if (!$linearProj) $h = $conv($h, "$n.proj_out");
            return $h + $res;
        };
        $h = $conv($x, 'conv_in');
        $skips = [$h];
        for ($i = 0; $i < $nb; $i++) {
            for ($j = 0; $this->un->has("down_blocks.$i.resnets.$j.conv1.weight"); $j++) {
                $h = $resnet($h, "down_blocks.$i.resnets.$j");
                if ($this->un->has("down_blocks.$i.attentions.$j.norm.weight")) $h = $transformer($h, "down_blocks.$i.attentions.$j", $headsOf($i));
                $skips[] = $h;
            }
            if ($this->un->has("down_blocks.$i.downsamplers.0.conv.weight")) { $h = $conv($h, "down_blocks.$i.downsamplers.0.conv", 2); $skips[] = $h; }
        }
        if ($this->un->has('mid_block.resnets.0.conv1.weight')) {
            $h = $resnet($h, 'mid_block.resnets.0');
            for ($j = 0; $this->un->has("mid_block.attentions.$j.norm.weight"); $j++) {
                $h = $transformer($h, "mid_block.attentions.$j", $headsOf($nb - 1));
                $h = $resnet($h, 'mid_block.resnets.' . ($j + 1));
            }
        }
        for ($i = 0; $i < $nb; $i++) {
            for ($j = 0; $this->un->has("up_blocks.$i.resnets.$j.conv1.weight"); $j++) {
                $h = $resnet(new Concat([$h, array_pop($skips)], 1), "up_blocks.$i.resnets.$j");
                if ($this->un->has("up_blocks.$i.attentions.$j.norm.weight")) $h = $transformer($h, "up_blocks.$i.attentions.$j", $headsOf($nb - 1 - $i));
            }
            if ($this->un->has("up_blocks.$i.upsamplers.0.conv.weight")) $h = $conv(new UpsampleNearest2d($h, 2), "up_blocks.$i.upsamplers.0.conv");
        }
        return $conv(new Silu(new GroupNorm($h, $groups, $W('conv_norm_out.weight'), $W('conv_norm_out.bias'), $eps)), 'conv_out');
    }

    /* ---- the VAE's decoder ---- */

    private function decoder(Expression $z): Expression
    {
        $W = fn(string $n) => $this->weight($this->va, $n);
        $groups = (int)($this->vaConfig['norm_num_groups'] ?? 32);
        $conv = fn(Expression $v, string $n) => new Conv2d($v, $W("$n.weight"), $W("$n.bias"), padding: intdiv($this->va->shape("$n.weight")[2], 2));
        $resnet = function (Expression $v, string $n) use ($W, $conv, $groups) {
            $h = $conv(new Silu(new GroupNorm($v, $groups, $W("$n.norm1.weight"), $W("$n.norm1.bias"), 1e-6)), "$n.conv1");
            $h = $conv(new Silu(new GroupNorm($h, $groups, $W("$n.norm2.weight"), $W("$n.norm2.bias"), 1e-6)), "$n.conv2");
            return ($this->va->has("$n.conv_shortcut.weight") ? $conv($v, "$n.conv_shortcut") : $v) + $h;
        };
        $attn = function (Expression $v, string $n) use ($W, $groups) {   /* one head over every position (the old names query/key/value/proj_attn, or to_q/to_k/to_v/to_out.0) */
            [$b, $c, $hh, $ww] = $v->shape->toArray();
            $old = $this->va->has("$n.query.weight");
            $nm = fn(string $new, string $o) => $old ? "$n.$o" : "$n.$new";
            $h = new GroupNorm($v, $groups, $W("$n.group_norm.weight"), $W("$n.group_norm.bias"), 1e-6);
            $h = new Reshape(new Permute(new Reshape($h, [$b, $c, $hh * $ww]), [0, 2, 1]), [$b, 1, $hh * $ww, $c]);
            $lin = fn(Expression $y, string $k) => new MatMul($y, new Permute(new Reshape($W("$k.weight"), [$c, $c]), [1, 0])) + $W("$k.bias");
            $a = new Attention($lin($h, $nm('to_q', 'query')), $lin($h, $nm('to_k', 'key')), $lin($h, $nm('to_v', 'value')));
            $o = $lin(new Reshape($a, [$b, $hh * $ww, $c]), $nm('to_out.0', 'proj_attn'));
            return new Reshape(new Permute($o, [0, 2, 1]), [$b, $c, $hh, $ww]) + $v;
        };
        $h = $conv(new Conv2d($z, $W('post_quant_conv.weight'), $W('post_quant_conv.bias')), 'decoder.conv_in');
        $h = $resnet($h, 'decoder.mid_block.resnets.0');
        $h = $attn($h, 'decoder.mid_block.attentions.0');
        $h = $resnet($h, 'decoder.mid_block.resnets.1');
        for ($i = 0; $this->va->has("decoder.up_blocks.$i.resnets.0.conv1.weight"); $i++) {
            for ($j = 0; $this->va->has("decoder.up_blocks.$i.resnets.$j.conv1.weight"); $j++) $h = $resnet($h, "decoder.up_blocks.$i.resnets.$j");
            if ($this->va->has("decoder.up_blocks.$i.upsamplers.0.conv.weight")) $h = $conv(new UpsampleNearest2d($h, 2), "decoder.up_blocks.$i.upsamplers.0.conv");
        }
        return $conv(new Silu(new GroupNorm($h, $groups, $W('decoder.conv_norm_out.weight'), $W('decoder.conv_norm_out.bias'), 1e-6)), 'decoder.conv_out');
    }
}
