<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * A byte-level BPE tokenizer (GPT-2 family: SmolLM2, Llama 3, Qwen, ...) read from a Hugging Face tokenizer.json.
 *
 * Supports what such files contain: added (special) tokens matched literally in the text, the Digits(individual_digits) and ByteLevel
 * pre-tokenizers, BPE merges, and the ByteLevel decoder. No normalizer, no post-processor (no BOS/EOS is added, as Hugging Face does for these models).
 */
final class Tokenizer
{
    /** @var array<string,int> token string (in the byte-to-unicode alphabet) => id */
    private array $vocab;
    /** @var array<int,string> */
    private array $tokens = [];
    /** @var array<string,int> "left right" => rank */
    private array $ranks = [];
    /** @var array<string,int> special token text => id */
    private array $special = [];
    private ?string $specialRegex = null;
    /** @var array<int,string> byte => the unicode character that stands for it */
    private array $byteToChar = [];
    /** @var array<string,int> */
    private array $charToByte = [];
    /** @var array<string,list<int>> the ids of a pre-token, remembered */
    private array $cache = [];

    public function __construct(string $path)
    {
        $json = json_decode(file_get_contents($path), true, 512, JSON_THROW_ON_ERROR);
        if (($json['model']['type'] ?? '') !== 'BPE') {
            throw new RuntimeException('Only BPE tokenizers are supported');
        }
        $this->vocab = $json['model']['vocab'];
        foreach ($this->vocab as $token => $id) {
            $this->tokens[$id] = $token;
        }
        foreach ($json['model']['merges'] as $rank => $merge) {
            // newer files list the pair as ["a", "b"], older ones as "a b"
            $this->ranks[is_array($merge) ? $merge[0] . ' ' . $merge[1] : $merge] = $rank;
        }
        foreach ($json['added_tokens'] as $t) {
            $this->special[$t['content']] = $t['id'];
            $this->tokens[$t['id']] = $t['content'];
        }
        if ($this->special) {
            $texts = array_keys($this->special);
            usort($texts, fn($a, $b) => strlen($b) <=> strlen($a));
            $this->specialRegex = '/(' . implode('|', array_map(fn($t) => preg_quote($t, '/'), $texts)) . ')/u';
        }
        // GPT-2's alphabet: printable bytes stand for themselves, the others are moved above 255
        $keep = array_merge(range(ord('!'), ord('~')), range(0xA1, 0xAC), range(0xAE, 0xFF));
        $n = 0;
        for ($b = 0; $b < 256; $b++) {
            $cp = in_array($b, $keep, true) ? $b : 256 + $n++;
            $ch = $cp < 0x80 ? chr($cp) : chr(0xC0 | $cp >> 6) . chr(0x80 | $cp & 0x3F);   // the code points here are below 0x800
            $this->byteToChar[$b] = $ch;
            $this->charToByte[$ch] = $b;
        }
    }

    /** @return list<int> */
    public function encode(string $text): array
    {
        $ids = [];
        $parts = $this->specialRegex ? preg_split($this->specialRegex, $text, -1, PREG_SPLIT_DELIM_CAPTURE | PREG_SPLIT_NO_EMPTY) : [$text];
        foreach ($parts as $part) {
            if (isset($this->special[$part])) {
                $ids[] = $this->special[$part];
                continue;
            }
            // Digits: every digit is a piece of its own
            foreach (preg_split('/(\p{N})/u', $part, -1, PREG_SPLIT_DELIM_CAPTURE | PREG_SPLIT_NO_EMPTY) as $piece) {
                // ByteLevel: the GPT-2 split
                preg_match_all("/'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+/u", $piece, $m);
                foreach ($m[0] as $word) {
                    foreach ($this->cache[$word] ??= $this->bpe($word) as $id) {
                        $ids[] = $id;
                    }
                }
            }
        }
        return $ids;
    }

    /** @param list<int> $ids */
    public function decode(array $ids, bool $skipSpecial = false): string
    {
        $bytes = '';
        foreach ($ids as $id) {
            $t = $this->tokens[$id] ?? throw new InvalidArgumentException("Unknown token id $id");
            if (in_array($id, $this->special, true)) {
                if (!$skipSpecial) {
                    $bytes .= $t;
                }
                continue;
            }
            foreach (preg_split('//u', $t, -1, PREG_SPLIT_NO_EMPTY) as $ch) {
                $bytes .= chr($this->charToByte[$ch]);
            }
        }
        return $bytes;
    }

    /** @return list<int> */
    private function bpe(string $word): array
    {
        $symbols = [];
        foreach (str_split($word) as $byte) {
            $symbols[] = $this->byteToChar[ord($byte)];
        }
        while (count($symbols) > 1) {
            $best = null;
            $bestRank = PHP_INT_MAX;
            for ($i = 0; $i < count($symbols) - 1; $i++) {
                $rank = $this->ranks[$symbols[$i] . ' ' . $symbols[$i + 1]] ?? null;
                if ($rank !== null && $rank < $bestRank) {
                    $bestRank = $rank;
                    $best = $i;
                }
            }
            if ($best === null) {
                break;
            }
            // merge every occurrence of the best pair, left to right
            $pair = [$symbols[$best], $symbols[$best + 1]];
            $out = [];
            for ($i = 0; $i < count($symbols); $i++) {
                if ($i < count($symbols) - 1 && $symbols[$i] === $pair[0] && $symbols[$i + 1] === $pair[1]) {
                    $out[] = $pair[0] . $pair[1];
                    $i++;
                } else {
                    $out[] = $symbols[$i];
                }
            }
            $symbols = $out;
        }
        return array_map(fn($s) => $this->vocab[$s], $symbols);
    }
}
