<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\Tensor;

/**
 * A prompt with images for Generator::generate() (QwenVision::prompt() makes it): the token ids with every image's placeholder tokens, the images'
 * embeddings and where they go, and the M-RoPE positions of every token (transformers' get_rope_index: [3][count(ids)]).
 *
 * The positions after an image advance by its largest side in blocks, not by its tokens, so the text after an image is at a position below its index:
 * shift() is that difference over the whole prompt. The Generator keeps the sequence's offset (the sum of its prompts' shifts, negative) and runs
 * the later tokens through Qwen3_5::decoderWithRopeOffset(): each at its place in the caches plus the offset, so a prompt that continues a sequence
 * (a second turn, with or without images) has the positions transformers' get_rope_index gives the whole sequence.
 */
final class MultimodalPrompt
{
    /**
     * @param list<int> $ids
     * @param list<array{int, Tensor}> $images the index of an image's first token in $ids, and its embeddings [tokens, hidden]
     * @param array{list<int>, list<int>, list<int>} $positions
     */
    public function __construct(public readonly array $ids, public readonly array $images, public readonly array $positions)
    {
    }

    /** the tokens up to the end of the last image: prefilled with their embeddings and positions; the rest are ordinary tokens */
    public function headLength(): int
    {
        if (!$this->images) return 0;
        [$at, $e] = $this->images[count($this->images) - 1];
        return $at + $e->shape[0];
    }

    /** how far the positions of the tokens after the last image are below their index (the class's note) */
    public function shift(): int
    {
        return count($this->ids) - (max($this->positions[0][count($this->ids) - 1], $this->positions[1][count($this->ids) - 1], $this->positions[2][count($this->ids) - 1]) + 1);
    }
}
