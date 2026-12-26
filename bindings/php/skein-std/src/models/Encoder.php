<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Add, Attention, Cast, Gelu, Graph, Input, L2Normalize, LayerNorm, Mean, MatMul, Permute, Reshape, Rope, Silu, Slice, Take};
use Skein\gguf\Weights;

/**
 * The BERT family as an embedding model (GGUF "bert": BERT, MiniLM, mxbai-embed-large, snowflake-arctic-embed; "nomic-bert": nomic-embed-text), read from a
 * GGUF file's tensors under their own names: embeddings (token + position + token type, or rotary positions for nomic-bert) with a LayerNorm, then
 * post-norm layers of bidirectional attention and a GELU (BERT) or SwiGLU (nomic-bert) MLP, then the file's pooling (mean or the first token) and an L2 normalisation.
 * One graph with the number of tokens symbolic (graph()); embed() tokenises with the file's WordPiece vocabulary: [CLS] text [SEP], as llama.cpp does, and runs
 * the text padded to a bucket of lengths with the padding masked (paddedGraph()): a plan per bucket, not per length (issue #17).
 */
final class Encoder
{
    public readonly array $config;
    public readonly \Skein\tokenizers\Tokenizer $tokenizer;
    private ?Graph $graph = null;
    private ?\Skein\Project $project = null;

    public function __construct(public readonly Weights $weights, private readonly array $options = ['backend' => 'ggml'])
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
        $tok = new Input('tokens', DType::Int64, ['seq']);
        $x = $this->layers($tok, null);
        $c = $this->config;
        $pooled = $c['pooling'] === 2 ? new Reshape(new Slice($x, [[0, 1], [null, null]]), [$c['hidden']]) : new Mean($x, [0]);
        return $this->graph = new Graph(['hidden' => $x, 'embedding' => new L2Normalize($pooled, -1)]);
    }

    /**
     * (issue #17) embed()'s graph: `tokens` padded to a bucket of lengths (Int64 [S]), `masked` (Bool [S, S]: true for the keys past the text) and
     * `pool` (Float32 [1, S]: 1/T for the text's rows, 0 for the padding) to `embedding`. The padding's keys are masked, so the text's rows are
     * its own (a row's values do not depend on the others but through attention); the padded rows are not pooled. One plan per bucket, not per length
     */
    private ?Graph $padded = null;

    private function paddedGraph(): Graph
    {
        if ($this->padded) return $this->padded;
        $c = $this->config;
        $x = $this->layers(new Input('tokens', DType::Int64, ['seq']), new Input('masked', DType::Bool, ['seq', 'seq']));
        $pooled = $c['pooling'] === 2 ? new Reshape(new Slice($x, [[0, 1], [null, null]]), [$c['hidden']]) : new Reshape(new MatMul(new Input('pool', DType::Float32, [1, 'seq']), $x), [$c['hidden']]);
        return $this->padded = new Graph(['embedding' => new L2Normalize($pooled, -1)]);
    }

    /** the padded length of a text of $t tokens: the least of 16, 24, 32, 48, 64, 96 ... (2^k and 1.5 * 2^k) that holds it, at most the context */
    public static function bucket(int $t, int $context = PHP_INT_MAX): int
    {
        for ($b = 16; ; $b *= 2) {
            if ($t <= $b) return max($t, min($b, $context));
            if ($t <= $b + $b / 2) return max($t, min((int)($b + $b / 2), $context));
        }
    }

    /** the layers over `tokens` (Int64 [T]): the hidden states [T, hidden]; $masked (Bool [T, T], true where a query does not see a key) or none */
    private function layers(Input $tok, ?Input $masked): \Skein\Expression
    {
        $c = $this->config;
        $nomic = $c['arch'] === 'nomic-bert';
        $H = $c['heads'];
        $D = intdiv($c['hidden'], $H);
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
            $a = new Reshape(new Permute(new Attention($q, $k, $v, $masked, null, false), [0, 2, 1, 3]), [$T, $c['hidden']]);
            $x = $this->norm($x + $this->linear($a, $p . 'attn_output', !$nomic), $p . 'attn_output_norm');
            if ($nomic) {
                $m = $this->linear(new Silu($this->linear($x, $p . 'ffn_gate', false)) * $this->linear($x, $p . 'ffn_up', false), $p . 'ffn_down', false);
            } else {
                $m = $this->linear(new Gelu($this->linear($x, $p . 'ffn_up')), $p . 'ffn_down');
            }
            $x = $this->norm($x + $m, $p . 'layer_output_norm');
        }
        return $x;
    }

    /** the embedding of a text (list of floats, L2-normalised), or of each text of a list */
    public function embed(string|array $text): array
    {
        if (is_array($text)) return array_map(fn($t) => $this->embed($t), $text);
        $ids = array_slice($this->tokenizer->encode($text, true), 0, $this->config['context']);
        if (!$this->project) {   // (issue #22: a model of the project, by its name, so that its cached plans go with it: compute() alone left them in
            // libskein's plan cache, which holds what a plan was made of, and a dropped Encoder that had embedded kept its weights, 89 MB for MiniLM-L6)
            $this->project = new \Skein\Project(backend: $this->options['backend'] ?? 'ggml', options: ['device' => $this->options['device'] ?? default_device($this->options['backend'] ?? 'ggml') ?? throw new \RuntimeException('The ' . ($this->options['backend'] ?? 'ggml') . ' backend has no device')]);
            $this->project->add($this->paddedGraph(), name: (string)($this->weights->file->metadata['general.name'] ?? $this->config['arch']));
        }
        $t = count($ids);
        $s = self::bucket($t, $this->config['context']);
        $masked = str_repeat(str_repeat("\0", $t) . str_repeat("\1", $s - $t), $s);   // (every query: the keys past the text masked)
        return $this->project->compute($this->paddedGraph(), [
            'tokens' => Buffer::fromString(pack('q*', ...array_pad($ids, $s, 0)))->view(DType::Int64, [$s]),
            'masked' => Buffer::fromString($masked)->view(DType::Bool, [$s, $s]),
            'pool' => Buffer::fromString(pack('g*', ...array_pad(array_fill(0, $t, 1.0 / $t), $s, 0.0)))->view(DType::Float32, [1, $s]),
        ], 'embedding')[0]->toArray();
    }
}
