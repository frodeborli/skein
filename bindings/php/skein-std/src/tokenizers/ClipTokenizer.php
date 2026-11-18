<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\tokenizers;

/**
 * CLIP's tokenizer (transformers' CLIPTokenizer, the text encoder of Stable Diffusion 1.x): read from vocab.json and merges.txt. The text is
 * lowercased with its whitespace collapsed, split as CLIP's pattern splits it (<|startoftext|>, <|endoftext|>, the English contractions, runs
 * of letters, single digits, runs of other characters), each piece in GPT-2's byte alphabet with "</w>" on its last symbol, merged by the
 * ranks of merges.txt. encode() gives <|startoftext|>, the tokens, <|endoftext|>, padded with <|endoftext|> (or cut) to $length.
 */
final class ClipTokenizer
{
    /** @var array<string,int> */
    private array $vocab;
    /** @var array<string,int> "a b" => rank */
    private array $ranks = [];
    /** @var array<int,string> */
    private array $byteToChar = [];
    /** @var array<string, list<string>> */
    private array $cache = [];
    public readonly int $bos;
    public readonly int $eos;

    /** $dir: a folder with vocab.json and merges.txt (a Stable Diffusion checkpoint's tokenizer/) */
    public function __construct(string $dir)
    {
        $this->vocab = json_decode(file_get_contents("$dir/vocab.json"), true, 512, JSON_THROW_ON_ERROR);
        $lines = preg_split('/\r?\n/', trim(file_get_contents("$dir/merges.txt")));
        $r = 0;
        foreach ($lines as $i => $l) {
            if ($i === 0 && str_starts_with($l, '#version')) continue;
            if ($l === '') continue;
            $this->ranks[$l] = $r++;
        }
        $keep = array_merge(range(ord('!'), ord('~')), range(0xA1, 0xAC), range(0xAE, 0xFF));
        $n = 0;
        for ($b = 0; $b < 256; $b++) {
            $cp = in_array($b, $keep, true) ? $b : 256 + $n++;
            $this->byteToChar[$b] = $cp < 0x80 ? chr($cp) : chr(0xC0 | $cp >> 6) . chr(0x80 | $cp & 0x3F);
        }
        $this->bos = $this->vocab['<|startoftext|>'];
        $this->eos = $this->vocab['<|endoftext|>'];
    }

    /** @return list<int> <|startoftext|>, the text's tokens, <|endoftext|>, then <|endoftext|> up to $length (cut to $length, the last one <|endoftext|>) */
    public function encode(string $text, int $length = 77): array
    {
        $text = mb_strtolower(trim(preg_replace('/\s+/u', ' ', $text)));
        preg_match_all("/<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/u", $text, $m);
        $ids = [$this->bos];
        foreach ($m[0] as $piece) {
            if (isset($this->vocab[$piece]) && str_starts_with($piece, '<|')) { $ids[] = $this->vocab[$piece]; continue; }
            foreach ($this->bpe($piece) as $tok) $ids[] = $this->vocab[$tok];
        }
        $ids = array_slice($ids, 0, $length - 1);
        $ids[] = $this->eos;
        while (count($ids) < $length) $ids[] = $this->eos;
        return $ids;
    }

    /** @return list<string> the merged symbols of one piece */
    private function bpe(string $piece): array
    {
        if (isset($this->cache[$piece])) return $this->cache[$piece];
        $syms = [];
        foreach (str_split($piece) as $byte) $syms[] = $this->byteToChar[ord($byte)];
        $syms[count($syms) - 1] .= '</w>';
        while (count($syms) > 1) {
            $best = null; $at = -1;
            for ($i = 0; $i < count($syms) - 1; $i++) {
                $r = $this->ranks[$syms[$i] . ' ' . $syms[$i + 1]] ?? null;
                if ($r !== null && ($best === null || $r < $best)) { $best = $r; $at = $i; }
            }
            if ($best === null) break;
            $a = $syms[$at]; $b = $syms[$at + 1];
            $out = [];
            for ($i = 0; $i < count($syms); $i++) {   /* (every occurrence of the pair, left to right) */
                if ($i < count($syms) - 1 && $syms[$i] === $a && $syms[$i + 1] === $b) { $out[] = $a . $b; $i++; }
                else $out[] = $syms[$i];
            }
            $syms = $out;
        }
        return $this->cache[$piece] = $syms;
    }
}
