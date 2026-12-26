<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\Graph;
use Skein\safetensors\Weights;

/**
 * (archs round 11) A causal language model that is only its recipe: the decoder and the states come from a SkeinLang file (Skein\Llm\FileRecipe)
 * run over the checkpoint's tensors under the names the recipe reads, and the Generator runs it like any model (one graph of run-time sizes, rows
 * in slots of state pools). No PHP class per architecture and no generated facade, so a new architecture needs only files: load() makes one of a
 * directory with a model.skein, or of any directory or GGUF file with its `recipe` argument.
 *
 * Only what the decoder contract holds: the text of a prompt, one token at a time or in chunks; no images, no speculative decoding, no training.
 */
final class RecipeLM extends CausalLM
{
    public function __construct(Weights $weights, array $config, \Skein\Llm\FileRecipe $recipe, DType $dtype = DType::Float32, ?DType $cacheDtype = null, string $numerics = 'exact', ...$runtime)
    {
        parent::__construct($weights, $config, $dtype, '', $cacheDtype, $numerics, ...$runtime);
        $this->recipe = $recipe;
        if (!$recipe->hasFlat()) {   // (compiler 4, item 1+4) it still runs: the Generator's slot pools then compile a plan per prompt length
            trigger_error("the recipe {$recipe->recipeFile} has no flat step: the Generator compiles a plan per prompt length; add one (flatDecoder(cfg): see docs/design/model-library.md, a recipe's entry points)", E_USER_WARNING);
        }
    }

    /** the recipe file */
    public function recipeFile(): string
    {
        return $this->recipe->recipeFile;
    }

    protected function embeddingName(): string
    {
        throw new \LogicException('a recipe reads the embedding table itself: no table of the host to name');
    }

    public function stateSpec(int $maxLen): array
    {
        return $this->recipeStateSpec($maxLen, DType::Float32);
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        return $this->recipeDecoder($maxLen, $embedInGraph, $sampleK, $slots, DType::Float32);
    }

    /** (compiler 4, item 1+4) the recipe's flat step (its flatDecoder(cfg)); a LogicException when it has none (the Generator then runs the batch form) */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        return $this->recipeFlatDecoder($maxLen, $rows, $pool, $sampleK, DType::Float32);
    }
}
