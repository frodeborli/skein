<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Add, Attention, Cast, Gelu, Graph, Input, L2Normalize, LayerNorm, Mean, MatMul, Permute, Reshape, Rope, Silu, Slice, Take};
use Skein\gguf\Weights;

/**
 * The BERT family as an embedding model (GGUF "bert": BERT, MiniLM, mxbai-embed-large, snowflake-arctic-embed; "nomic-bert": nomic-embed-text), read from a
 * GGUF file's tensors under their own names: embeddings (token + position + token type, or rotary positions for nomic-bert) with a LayerNorm, then
 * post-norm layers of bidirectional attention and a GELU (BERT) or SwiGLU (nomic-bert) MLP, then the file's pooling (mean or the first token) and an L2 normalisation.
 * One graph with the number of tokens symbolic; embed() tokenises with the file's WordPiece vocabulary: [CLS] text [SEP], as llama.cpp does.
 */
final class Encoder
{
    public readonly array $config;
    public readonly \Skein\tokenizers\Tokenizer $tokenizer;
    private ?Graph $graph = null;
    private ?\Skein\Project $project = null;

    public function __construct(public readonly Weights $weights, private readonly array $options = ['backend' => 'ggml', 'device' => 'ggml-cuda:0'])
    {
        $m = $weights->file->metadata;
        $a = $weights->arch;
        $this->config = [
            'arch' => $a, 'layers' => (int)$m["$a.block_count"], 'hidden' => (int)$m["$a.embedding_length"], 'heads' => (int)$m["$a.attention.head_count"],
            'eps' => (float)($m["$a.attention.layer_norm_epsilon"] ?? 1e-12), 'pooling' => (int)($m["$a.pooling_type"] ?? 1),   // llama.cpp's: 0 none, 1 mean, 2 first token (CLS)
            'theta' => (float)($m["$a.rope.freq_base"] ?? 10000.0), 'context' => (int)($m["$a.context_length"] ?? 512),
        ];
        $this->tokenizer = $weights->tokenizer();
    }

    private function f(string $name): \Skein\Expression|Tensor
    {
        return $this->weights->converted($name, DType::Float32);
    }

    private function linear(\Skein\Expression $x, string $name, bool $bias = true): \Skein\Expression
    {
        $y = new MatMul($x, new Permute($this->f("$name.weight"), [1, 0]));
        return $bias && $this->weights->has("$name.bias") ? $y + $this->f("$name.bias") : $y;
    }

    private function norm(\Skein\Expression $x, string $name): \Skein\Expression
    {
        return new LayerNorm($x, $this->f("$name.weight"), $this->f("$name.bias"), $this->config['eps']);
    }

    /** the graph: `tokens` (Int64 [T]) to `embedding` (Float32 [hidden], pooled and L2-normalised) and `hidden` (Float32 [T, hidden]) */
    public function graph(): Graph
    {
        if ($this->graph) return $this->graph;
        $c = $this->config;
        $nomic = $c['arch'] === 'nomic-bert';
        $H = $c['heads'];
        $D = intdiv($c['hidden'], $H);
        $tok = new Input('tokens', DType::Int64, ['seq']);
        $T = $tok->shape[0];
        $x = new Take($this->f('token_embd.weight'), $tok, 0) + new Take($this->f('token_types.weight'), new \Skein\Arange(0, 1), 0);   // token type 0 for every token
        if (!$nomic) $x = $x + new Take($this->f('position_embd.weight'), new \Skein\Arange(0, $T), 0);
        $x = $this->norm($x, 'token_embd_norm');
        $pos = new \Skein\Arange(0, $T);
        for ($l = 0; $l < $c['layers']; $l++) {
            $p = "blk.$l.";
            if ($nomic) {
                $qkv = $this->linear($x, $p . 'attn_qkv', false);
                $q = new Slice($qkv, [[null, null], [0, $c['hidden']]]);
                $k = new Slice($qkv, [[null, null], [$c['hidden'], 2 * $c['hidden']]]);
                $v = new Slice($qkv, [[null, null], [2 * $c['hidden'], 3 * $c['hidden']]]);
            } else {
                [$q, $k, $v] = [$this->linear($x, $p . 'attn_q'), $this->linear($x, $p . 'attn_k'), $this->linear($x, $p . 'attn_v')];
            }
            $heads = fn($e) => new Permute(new Reshape($e, [1, $T, $H, $D]), [0, 2, 1, 3]);   // [1, H, T, D]
            [$q, $k, $v] = [$heads($q), $heads($k), $heads($v)];
            if ($nomic) {
                $q = new Rope($q, $pos, $c['theta']);
                $k = new Rope($k, $pos, $c['theta']);
            }
            $a = new Reshape(new Permute(new Attention($q, $k, $v, null, null, false), [0, 2, 1, 3]), [$T, $c['hidden']]);
            $x = $this->norm($x + $this->linear($a, $p . 'attn_output', !$nomic), $p . 'attn_output_norm');
            if ($nomic) {
                $m = $this->linear(new Silu($this->linear($x, $p . 'ffn_gate', false)) * $this->linear($x, $p . 'ffn_up', false), $p . 'ffn_down', false);
            } else {
                $m = $this->linear(new Gelu($this->linear($x, $p . 'ffn_up')), $p . 'ffn_down');
            }
            $x = $this->norm($x + $m, $p . 'layer_output_norm');
        }
        $pooled = $c['pooling'] === 2 ? new Reshape(new Slice($x, [[0, 1], [null, null]]), [$c['hidden']]) : new Mean($x, [0]);
        return $this->graph = new Graph(['hidden' => $x, 'embedding' => new L2Normalize($pooled, -1)]);
    }

    /** the embedding of a text (list of floats, L2-normalised), or of each text of a list */
    public function embed(string|array $text): array
    {
        if (is_array($text)) return array_map(fn($t) => $this->embed($t), $text);
        $ids = array_slice($this->tokenizer->encode($text, true), 0, $this->config['context']);
        if (!$this->project) {   // (issue #22: a model of the project, by its name, so that its cached plans go with it: compute() alone left them in
            // libskein's plan cache, which holds what a plan was made of, and a dropped Encoder that had embedded kept its weights, 89 MB for MiniLM-L6)
            $this->project = new \Skein\Project(backend: $this->options['backend'], options: ['device' => $this->options['device']]);
            $this->project->add($this->graph(), name: (string)($this->weights->file->metadata['general.name'] ?? $this->config['arch']));
        }
        $in = Buffer::fromString(pack('q*', ...$ids))->view(DType::Int64, [count($ids)]);
        return $this->project->compute($this->graph(), ['tokens' => $in], 'embedding')[0]->toArray();
    }
}
