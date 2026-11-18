<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\data;

use Skein\tokenizers\Tokenizer;

/**
 * Tokenized documents: the token ids of every document, packed (Int32) with the offsets of the documents, so a corpus of millions of tokens is a
 * string, not PHP arrays. encode() runs the tokenizer over a list of documents (with its special tokens: Llama 3's BOS) and appends $eos.
 */
final class Tokens
{
    /** @param list<int> $offsets the start of each document in $ids (in tokens) and the end */
    private function __construct(private readonly string $ids, private readonly array $offsets)
    {
    }

    /** @param list<string> $docs */
    public static function encode(array $docs, Tokenizer $tokenizer, bool $special = true, ?int $eos = null): self
    {
        $ids = '';
        $off = [0];
        $n = 0;
        foreach ($docs as $d) {
            $t = $tokenizer->encode($d, $special);
            if ($eos !== null) $t[] = $eos;
            if ($t) $ids .= pack('l*', ...$t);
            $n += count($t);
            $off[] = $n;
        }
        return new self($ids, $off);
    }

    /** @param list<list<int>> $docs token ids per document (tests, other tokenizers) */
    public static function fromIds(array $docs): self
    {
        $ids = '';
        $off = [0];
        foreach ($docs as $t) { if ($t) $ids .= pack('l*', ...$t); $off[] = end($off) + count($t); }
        return new self($ids, $off);
    }

    public function count(): int { return count($this->offsets) - 1; }
    public function total(): int { return $this->offsets[count($this->offsets) - 1]; }
    public function length(int $doc): int { return $this->offsets[$doc + 1] - $this->offsets[$doc]; }

    /** @return list<int> $len tokens of document $doc from $from */
    public function slice(int $doc, int $from, int $len): array
    {
        return $len > 0 ? array_values(unpack("l$len", $this->ids, 4 * ($this->offsets[$doc] + $from))) : [];
    }

    /** @return list<int> the tokens of document $doc */
    public function doc(int $doc): array
    {
        $len = $this->length($doc);
        return $len ? array_values(unpack("l$len", $this->ids, 4 * $this->offsets[$doc])) : [];
    }
}
