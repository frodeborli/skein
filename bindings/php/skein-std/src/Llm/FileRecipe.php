<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\Llm;

use Buffers\DType;

/**
 * (archs round 11) A language model decoder given as a SkeinLang file, with no generated facade: any file that exports states(cfg, cap, pool, kvDtype,
 * stateDtype) and decoder(cfg) as CausalRecipe describes. What a facade of Skein\Llm is for a recipe shipped with Skein, this is for a recipe that
 * sits next to a checkpoint (model.skein) or is downloaded: a new architecture of known operations needs only its files. Skein\models\RecipeLM runs it.
 */
final class FileRecipe extends CausalRecipe
{
    /** @param string $file the recipe (a .skein file) */
    public function __construct(public readonly string $recipeFile, \Skein\safetensors\Weights $weights, array $config, DType $weightDtype = DType::Float32,
        ?DType $cacheDtype = null)
    {
        if (!is_file($recipeFile)) throw new \InvalidArgumentException("the recipe $recipeFile does not exist");
        $need = self::requires($recipeFile);
        if ($need !== null && version_compare((string)phpversion('skein'), $need, '<')) throw new \RuntimeException("the recipe $recipeFile requires Skein $need; this is Skein " . phpversion('skein'));
        parent::__construct($weights, $config, $weightDtype, $cacheDtype);
    }

    /**
     * The lowest Skein version a recipe says it needs: a line `// requires skein <version>` among the comments before its `skein 1;` (the version as
     * the extension reports it: 0.1.0-beta2). Null: it says none (skein-recipes' index.json states it too, for what a host downloads)
     */
    public static function requires(string $recipeFile): ?string
    {
        $head = (string)file_get_contents($recipeFile, false, null, 0, 4096);
        return preg_match('~^//\s*requires\s+skein\s+(\S+)\s*$~mi', $head, $m) ? $m[1] : null;
    }

    protected function file(): string
    {
        return $this->recipeFile;
    }

    public function states(int $cap, int $pool, mixed $kvDtype, mixed $stateDtype): array
    {
        return $this->call('states', [$cap, $pool, $kvDtype, $stateDtype], null)['outputs'];
    }

    /** (compiler 4, item 1+4) whether the file defines flatDecoder(cfg) (the recipe contract's optional flat step) */
    public function hasFlat(): bool
    {
        return (bool)preg_match('/^flatDecoder\s*\(/m', (string)file_get_contents($this->recipeFile));
    }

    public function flatDecoder(\Buffers\Tensor|\Skein\Expression $tokens, \Buffers\Tensor|\Skein\Expression $tpos, \Buffers\Tensor|\Skein\Expression $positions, \Buffers\Tensor|\Skein\Expression $slots,
        \Buffers\Tensor|\Skein\Expression $starts, \Buffers\Tensor|\Skein\Expression $last, \Buffers\Tensor|\Skein\Expression|array $state): array
    {
        return $this->call('flatDecoder', [], ['tokens' => $tokens, 'tpos' => $tpos, 'positions' => $positions, 'slots' => $slots, 'starts' => $starts, 'last' => $last, 'state' => $state])['outputs'];
    }

    public function decoder(\Buffers\Tensor|\Skein\Expression $tokens, \Buffers\Tensor|\Skein\Expression $positions, \Buffers\Tensor|\Skein\Expression $slots, \Buffers\Tensor|\Skein\Expression|array $state): array
    {
        return $this->call('decoder', [], ['tokens' => $tokens, 'positions' => $positions, 'slots' => $slots, 'state' => $state])['outputs'];
    }
}
