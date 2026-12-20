<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType};
use Skein\Graph;

/**
 * An embedding model that is a decoder (GGUF qwen3 with a pooling type: Qwen3-Embedding): the final normed hidden states of the prompt, pooled as the file says
 * (llama.cpp's pooling_type: 1 mean, 2 first token, 3 last token), L2-normalised. The model's forward() graph per prompt length (its logits are not asked for).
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

    public function __construct(private readonly CausalLM $model, private readonly array $options = ['backend' => 'ggml', 'device' => 'ggml-cuda:0'])
    {
        $m = $model->weights->file->metadata;
        $a = $model->weights->arch;
        $this->pooling = (int)($m["$a.pooling_type"] ?? 3);
        $this->addEos = (bool)($m['tokenizer.ggml.add_eos_token'] ?? false);
        $this->eos = (int)($m['tokenizer.ggml.eos_token_id'] ?? 0);
        $this->tokenizer = $model->weights->tokenizer();
    }

    public function embed(string|array $text): array
    {
        if (is_array($text)) return array_map(fn($t) => $this->embed($t), $text);
        $ids = $this->tokenizer->encode($text, true);
        if ($this->addEos) $ids[] = $this->eos;
        $T = count($ids);
        $this->project ??= new \Skein\Project(backend: $this->options['backend'], options: ['device' => $this->options['device']]);
        if (!isset($this->graphs[$T])) {   // (issue #22: the model's graph in the project under its name, so that its cached plans go with it)
            $this->graphs[$T] = $this->model->forward($T)->withTaps(['norm']);
            $this->project->add($this->graphs[$T], name: $this->model->setting('name') ?? (string)($this->model->config['model_type'] ?? 'embedder'));
        }
        $g = $this->graphs[$T];
        $h = $this->project->compute($g, ['tokens' => Buffer::fromString(pack('q*', ...$ids))->view(DType::Int64, [$T])], 'norm')[0]->toArray();
        if (is_array($h[0][0] ?? null)) $h = $h[0];   // [1, T, hidden] or [T, hidden]
        $v = match ($this->pooling) {
            1 => array_map(fn(...$col) => array_sum($col) / $T, ...$h),
            2 => $h[0],
            default => $h[$T - 1],
        };
        $n = sqrt(array_sum(array_map(fn($x) => $x * $x, $v)));
        return array_map(fn($x) => $x / $n, $v);
    }
}
