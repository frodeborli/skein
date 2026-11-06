<?php
namespace Skein\tokenizers;

/**
 * A byte-level BPE tokenizer (GPT-2 family: SmolLM2, Llama 3, Qwen, ...) read from a Hugging Face tokenizer.json.
 *
 * Supports what such files contain: the normalizers NFC, NFD, NFKC, NFKD, Lowercase and Sequence of them; the pre-tokenizers Split (a regex, behaviours Isolated and Removed, invert),
 * Digits, ByteLevel (with or without its own GPT-2 split) and Sequence of them; BPE merges (the ["a", "b"] and "a b" forms); added tokens (special tokens are matched literally in the text,
 * before anything else); TemplateProcessing (a BOS or EOS added around the text, if you ask for it); and the ByteLevel decoder. WordPiece, Unigram and byte-fallback models are not supported.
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
    public private(set) array $special = [];
    private ?string $specialRegex = null;
    /** @var array<int,string> byte => the unicode character that stands for it */
    private array $byteToChar = [];
    /** @var array<string,int> */
    private array $charToByte = [];
    /** @var array<string,list<int>> the ids of a pre-token, remembered */
    private array $cache = [];
    /** @var list<array{string, string, bool}> the normalizers: [kind, ..] */
    private array $normalizers = [];
    /** @var list<array> the pre-tokenizer steps */
    private array $pre = [];
    /** @var list<int|string> the template of a single sequence: ids of special tokens and the string 'A' for the text */
    private array $template = ['A'];
    private bool $ignoreMerges = false;

    /** @param string|array $source a tokenizer.json file, or its contents decoded (fromGguf() makes them from a GGUF file's metadata) */
    public function __construct(string|array $source)
    {
        $json = is_array($source) ? $source : json_decode(file_get_contents($source), true, 512, JSON_THROW_ON_ERROR);
        if (($json['model']['type'] ?? '') !== 'BPE') {
            throw new \RuntimeException('Only BPE tokenizers are supported');
        }
        if ($json['model']['byte_fallback'] ?? false) {
            throw new \RuntimeException('Tokenizers with byte fallback are not supported');
        }
        $this->ignoreMerges = (bool)($json['model']['ignore_merges'] ?? false);
        $this->vocab = $json['model']['vocab'];
        foreach ($this->vocab as $token => $id) {
            $this->tokens[$id] = $token;
        }
        foreach ($json['model']['merges'] as $rank => $merge) {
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
        $this->readNormalizer($json['normalizer'] ?? null);
        $this->readPre($json['pre_tokenizer'] ?? null);
        $this->readPost($json['post_processor'] ?? null);
        // GPT-2's alphabet: printable bytes stand for themselves, the others are moved above 255
        $keep = array_merge(range(ord('!'), ord('~')), range(0xA1, 0xAC), range(0xAE, 0xFF));
        $n = 0;
        for ($b = 0; $b < 256; $b++) {
            $cp = in_array($b, $keep, true) ? $b : 256 + $n++;
            $ch = $cp < 0x80 ? chr($cp) : chr(0xC0 | $cp >> 6) . chr(0x80 | $cp & 0x3F);
            $this->byteToChar[$b] = $ch;
            $this->charToByte[$ch] = $b;
        }
    }

    /** the pre-tokenizers of llama.cpp's pre-tokenizer names (tokenizer.ggml.pre), as tokenizer.json says them */
    private const GGUF_PRE = [
        'smollm' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Digits', 'individual_digits' => true], ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => true]]],
        'gpt2' => ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => true],
        'default' => ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => true],
        'qwen2' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
        'llama-bpe' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
    ];

    /**
     * The tokenizer of a GGUF file's metadata (tokenizer.ggml.*): byte-level BPE ("gpt2") with the pre-tokenizer llama.cpp names (tokenizer.ggml.pre: smollm, gpt2,
     * qwen2, llama-bpe); control and user-defined tokens are special (matched literally).
     */
    public static function fromGguf(array $meta): self
    {
        if (($meta['tokenizer.ggml.model'] ?? '') !== 'gpt2') {
            throw new \RuntimeException("Only byte-level BPE GGUF tokenizers (tokenizer.ggml.model gpt2) are supported, not '" . ($meta['tokenizer.ggml.model'] ?? '') . "'");
        }
        $pre = $meta['tokenizer.ggml.pre'] ?? 'default';
        $tokens = $meta['tokenizer.ggml.tokens'];
        $types = $meta['tokenizer.ggml.token_type'] ?? [];
        $added = [];
        foreach ($types as $id => $t) if ($t === 3 || $t === 4) $added[] = ['id' => $id, 'content' => $tokens[$id]];
        return new self([
            'model' => ['type' => 'BPE', 'vocab' => array_flip($tokens), 'merges' => $meta['tokenizer.ggml.merges'] ?? []],
            'added_tokens' => $added,
            'pre_tokenizer' => self::GGUF_PRE[$pre] ?? throw new \RuntimeException("The GGUF pre-tokenizer '$pre' is not known here"),
        ]);
    }

    private function readNormalizer(?array $n): void
    {
        if ($n === null) {
            return;
        }
        match ($n['type']) {
            'Sequence' => array_map(fn($s) => $this->readNormalizer($s), $n['normalizers']),
            'NFC', 'NFD', 'NFKC', 'NFKD', 'Lowercase' => $this->normalizers[] = [$n['type']],
            default => throw new \RuntimeException("The normalizer {$n['type']} is not supported"),
        };
    }

    private function readPre(?array $p): void
    {
        if ($p === null) {
            return;
        }
        switch ($p['type']) {
            case 'Sequence':
                foreach ($p['pretokenizers'] as $s) {
                    $this->readPre($s);
                }
                return;
            case 'Split':
                $regex = $p['pattern']['Regex'] ?? (isset($p['pattern']['String']) ? preg_quote($p['pattern']['String'], '/') : throw new \RuntimeException('Unsupported Split pattern'));
                if (!in_array($p['behavior'], ['Isolated', 'Removed'], true)) {
                    throw new \RuntimeException("The Split behavior {$p['behavior']} is not supported");
                }
                $this->pre[] = ['split', '/(' . str_replace('/', '\/', $regex) . ')/u', $p['behavior'] === 'Removed', (bool)($p['invert'] ?? false)];
                return;
            case 'Digits':
                $this->pre[] = ['split', $p['individual_digits'] ?? false ? '/(\p{N})/u' : '/(\p{N}+)/u', false, false];
                return;
            case 'ByteLevel':
                if ($p['add_prefix_space'] ?? false) {
                    $this->pre[] = ['prefix'];
                }
                if ($p['use_regex'] ?? true) {
                    $this->pre[] = ['split', "/('s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+)/u", false, false];
                }
                return;
            default:
                throw new \RuntimeException("The pre-tokenizer {$p['type']} is not supported");
        }
    }

    private function readPost(?array $p): void
    {
        if ($p === null) {
            return;
        }
        if ($p['type'] === 'Sequence') {
            foreach ($p['processors'] as $s) {
                $this->readPost($s);
            }
            return;
        }
        if ($p['type'] !== 'TemplateProcessing') {
            return;
        }
        $tpl = [];
        foreach ($p['single'] as $item) {
            if (isset($item['SpecialToken'])) {
                $id = $p['special_tokens'][$item['SpecialToken']['id']]['ids'][0] ?? null;
                $tpl[] = $id ?? throw new \RuntimeException('TemplateProcessing names an unknown special token');
            } else {
                $tpl[] = 'A';
            }
        }
        $this->template = $tpl;
    }

    private function normalize(string $text): string
    {
        foreach ($this->normalizers as [$kind]) {
            if ($kind === 'Lowercase') {
                $text = mb_strtolower($text);
                continue;
            }
            if (!preg_match('/[^\x00-\x7F]/', $text)) {
                continue;   // ASCII is normalised already, in every form
            }
            if (!class_exists(\Normalizer::class)) {
                throw new \RuntimeException("The normalizer $kind needs the intl extension");
            }
            $form = constant(\Normalizer::class . '::' . $kind);
            $text = \Normalizer::normalize($text, $form);
        }
        return $text;
    }

    /** @return list<string> the pieces of $text after the pre-tokenizers */
    private function pieces(string $text): array
    {
        $pieces = [$text];
        foreach ($this->pre as $step) {
            if ($step[0] === 'prefix') {
                $pieces[0] = ' ' . $pieces[0];
                continue;
            }
            [, $re, $remove, $invert] = $step;
            $out = [];
            foreach ($pieces as $piece) {
                foreach (preg_split($re, $piece, -1, PREG_SPLIT_DELIM_CAPTURE | PREG_SPLIT_NO_EMPTY) as $k => $part) {
                    // with DELIM_CAPTURE and NO_EMPTY the parts alternate between gaps and matches, but a gap can be missing: classify by matching again
                    $isMatch = (bool)preg_match($re, $part, $m) && $m[0] === $part;
                    if ($remove && $isMatch !== $invert) {
                        continue;
                    }
                    $out[] = $part;
                }
            }
            $pieces = $out;
        }
        return $pieces;
    }

    /**
     * @param bool $addSpecial add what the post-processor adds (a BOS token, for the models that have one): Hugging Face's add_special_tokens
     * @return list<int>
     */
    public function encode(string $text, bool $addSpecial = false): array
    {
        $ids = [];
        $parts = $this->specialRegex ? preg_split($this->specialRegex, $text, -1, PREG_SPLIT_DELIM_CAPTURE | PREG_SPLIT_NO_EMPTY) : [$text];
        foreach ($parts as $part) {
            if (isset($this->special[$part])) {
                $ids[] = $this->special[$part];
                continue;
            }
            foreach ($this->pieces($this->normalize($part)) as $word) {
                foreach ($this->cache[$word] ??= $this->bpe($word) as $id) {
                    $ids[] = $id;
                }
            }
        }
        if ($addSpecial && $this->template !== ['A']) {
            $out = [];
            foreach ($this->template as $item) {
                if ($item === 'A') {
                    array_push($out, ...$ids);
                } else {
                    $out[] = $item;
                }
            }
            return $out;
        }
        return $ids;
    }

    /** @param list<int> $ids */
    public function decode(array $ids, bool $skipSpecial = false): string
    {
        $bytes = '';
        foreach ($ids as $id) {
            $t = $this->tokens[$id] ?? throw new \InvalidArgumentException("Unknown token id $id");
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

    public function id(string $token): int
    {
        return $this->special[$token] ?? $this->vocab[$token] ?? throw new \OutOfBoundsException("No token '$token'");
    }

    /** @return list<int> */
    private function bpe(string $word): array
    {
        $symbols = [];
        foreach (str_split($word) as $byte) {
            $symbols[] = $this->byteToChar[ord($byte)];
        }
        if ($this->ignoreMerges && isset($this->vocab[implode('', $symbols)])) {
            return [$this->vocab[implode('', $symbols)]];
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
