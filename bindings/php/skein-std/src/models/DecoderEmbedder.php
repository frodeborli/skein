<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType};
use Skein\Graph;

/**
 * An embedding model that is a decoder (GGUF qwen3 with a pooling type: Qwen3-Embedding): the final normed hidden states of the prompt, pooled as the file says
 * (llama.cpp's pooling_type: 1 mean, 2 first token, 3 last token), L2-normalised. The model's forward() graph per bucket of prompt lengths (its logits are
 * not asked for): a prompt is padded to its bucket (16, 24, 32, 48, 64, 96 ...: each a power of two or 1.5 times one, so at most a third of a run is
 * padding), which the causal attention keeps out of the prompt's own rows (issue #17: a graph per distinct length, without a bound, grew a server's
 * memory with every new length). The graphs are the model's in a project of the embedder's own, under the model's name: dropped with it, their
 * cached plans go too (issue #22).
 */
final class DecoderEmbedder
{
    /** @var array<int, Graph> */
    private array $graphs = [];
    private ?\Skein\Project $project = null;
    public readonly \Skein\tokenizers\Tokenizer $tokenizer;
    private readonly int $pooling;
    private readonly bool $addEos;
    private readonly int $eos;
    private readonly int $context;

    public function __construct(private readonly CausalLM $model, private readonly array $options = ['backend' => 'ggml'])
    {
        $m = $model->weights->file->metadata;
        $a = $model->weights->arch;
        $this->pooling = (int)($m["$a.pooling_type"] ?? 3);
        $this->addEos = (bool)($m['tokenizer.ggml.add_eos_token'] ?? false);
        $this->eos = (int)($m['tokenizer.ggml.eos_token_id'] ?? 0);
        $this->context = (int)($m["$a.context_length"] ?? PHP_INT_MAX);
        $this->tokenizer = $model->weights->tokenizer();
    }

    public function embed(string|array $text): array
    {
        if (is_array($text)) return array_map(fn($t) => $this->embed($t), $text);
        $ids = $this->tokenizer->encode($text, true);
        if ($this->addEos) $ids[] = $this->eos;
        $T = count($ids);
        $B = max($T, min(self::bucket($T), $this->context));   // (not past the model's context)
        $this->project ??= new \Skein\Project(backend: $this->options['backend'] ?? 'ggml', options: ['device' => $this->options['device'] ?? default_device($this->options['backend'] ?? 'ggml') ?? throw new \RuntimeException('The ' . ($this->options['backend'] ?? 'ggml') . ' backend has no device')]);
        if (!isset($this->graphs[$B])) {
            $this->graphs[$B] = $this->model->forward($B)->withTaps(['norm']);
            $this->project->add($this->graphs[$B], name: $this->model->setting('name') ?? (string)($this->model->config['model_type'] ?? 'embedder'));
        }
        $tokens = array_pad($ids, $B, $ids[$T - 1]);   // (the padding: after the prompt, which causal attention does not let it see)
        $h = $this->project->compute($this->graphs[$B], ['tokens' => Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$B])], 'norm')[0]->toArray();
        if (is_array($h[0][0] ?? null)) $h = $h[0];   // [1, B, hidden] or [B, hidden]
        $h = array_slice($h, 0, $T);
        $v = match ($this->pooling) {
            1 => array_map(fn(...$col) => array_sum($col) / $T, ...$h),
            2 => $h[0],
            default => $h[$T - 1],
        };
        $n = sqrt(array_sum(array_map(fn($x) => $x * $x, $v)));
        return array_map(fn($x) => $x / $n, $v);
    }

    /** (issue #17) the padded length of a prompt of $t tokens: the least of 16, 24, 32, 48, 64, 96 ... (2^k and 1.5 * 2^k) that holds it */
    public static function bucket(int $t): int
    {
        for ($b = 16; ; $b *= 2) {
            if ($t <= $b) return $b;
            if ($t <= $b + $b / 2) return (int)($b + $b / 2);
        }
    }
}
