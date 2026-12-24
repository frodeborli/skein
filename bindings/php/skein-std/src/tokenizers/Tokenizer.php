<?php // SPDX-License-Identifier: MIT OR Apache-2.0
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
    public readonly array $special;
    /** @var array<string, list<string>> the special texts by their first byte, the longest first (vocabularies with thousands of them: Gemma) */
    private array $specialByFirst = [];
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
    /** llama.cpp's "gemma4" vocabulary: BPE merges on the raw UTF-8 characters of the text with its spaces made U+2581, split at newlines only; bytes of unknown characters are the <0xXX> tokens */
    private bool $raw = false;
    /** SentencePiece BPE (llama.cpp's "llama" vocabularies: Gemma, Mistral, Phi-3): the scores of the tokens, merged highest first, with byte fallback */
    private ?array $scores = null;
    private bool $spacePrefix = true;
    /** WordPiece (llama.cpp's "bert" vocabularies: BERT, nomic-bert, the embedding models): the id of the unknown token; a word's first piece is the vocabulary's "▁piece", the next ones bare */
    private ?int $wordPieceUnk = null;

    /** @param string|array $source a tokenizer.json file, or its contents decoded (fromGguf() makes them from a GGUF file's metadata) */
    public function __construct(string|array $source)
    {
        if (is_string($source) && !is_file($source)) throw new \RuntimeException("No tokenizer file '$source'" . (str_ends_with($source, '/tokenizer.json') ? ': the model directory has no tokenizer.json' : ''));
        $json = is_array($source) ? $source : json_decode(file_get_contents($source), true, 512, JSON_THROW_ON_ERROR);
        if (($json['model']['type'] ?? '') === 'WordPiece') {
            $this->vocab = $json['model']['vocab'];
            $this->wordPieceUnk = (int)$json['model']['unk'];
            foreach ($this->vocab as $token => $id) $this->tokens[$id] = $token;
            $this->special = array_column($json['added_tokens'], 'id', 'content');
            $this->indexSpecial();
            $this->template = array_merge($json['cls'] !== null ? [$json['cls']] : [], ['A'], $json['sep'] !== null ? [$json['sep']] : []);
            return;
        }
        if (($json['model']['type'] ?? '') === 'SPM') {
            $this->vocab = $json['model']['vocab'];
            $this->scores = $json['model']['scores'];
            $this->spacePrefix = (bool)$json['model']['add_space_prefix'];
            foreach ($this->vocab as $token => $id) $this->tokens[$id] = $token;
            foreach ($json['added_tokens'] as $t) $this->tokens[$t['id']] = $t['content'];
            $this->special = array_column($json['added_tokens'], 'id', 'content');
            $this->indexSpecial();
            $this->template = $json['bos'] !== null ? [$json['bos'], 'A'] : ['A'];
            return;
        }
        if (($json['model']['type'] ?? '') !== 'BPE') {
            throw new \RuntimeException('Only BPE tokenizers are supported');
        }
        if ($json['model']['byte_fallback'] ?? false) {
            throw new \RuntimeException('Tokenizers with byte fallback are not supported');
        }
        $this->ignoreMerges = (bool)($json['model']['ignore_merges'] ?? false);
        $this->raw = (bool)($json['model']['raw'] ?? false);
        $this->vocab = $json['model']['vocab'];
        foreach ($this->vocab as $token => $id) {
            $this->tokens[$id] = $token;
        }
        foreach ($json['model']['merges'] as $rank => $merge) {
            $this->ranks[is_array($merge) ? $merge[0] . ' ' . $merge[1] : $merge] = $rank;
        }
        foreach ($json['added_tokens'] as $t) $this->tokens[$t['id']] = $t['content'];
        $this->special = array_column($json['added_tokens'], 'id', 'content');
        $this->indexSpecial();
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
        'qwen35' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
        'tekken' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
        /* o200k (GPT-4o, gpt-oss): llama.cpp's GPT4O pre-tokenizer, the tokenizer.json's regex */
        'gpt-4o' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
        'llama-bpe' => ['type' => 'Sequence', 'pretokenizers' => [['type' => 'Split', 'pattern' => ['Regex' => "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"], 'behavior' => 'Isolated', 'invert' => false],
            ['type' => 'ByteLevel', 'add_prefix_space' => false, 'use_regex' => false]]],
    ];

    /**
     * The tokenizer of a GGUF file's metadata (tokenizer.ggml.*): byte-level BPE ("gpt2") with the pre-tokenizer llama.cpp names (tokenizer.ggml.pre: smollm, gpt2,
     * qwen2, qwen35, llama-bpe, gpt-4o); control and user-defined tokens are special (matched literally).
     */
    public static function fromGguf(array $meta): self
    {
        if (($meta['tokenizer.ggml.model'] ?? '') === 'llama') {   /* SentencePiece BPE: scores, byte fallback, the space prefix */
            $tokens = $meta['tokenizer.ggml.tokens'];
            $types = $meta['tokenizer.ggml.token_type'] ?? [];
            $added = [];
            foreach ($types as $id => $t) if ($t === 3 || $t === 4) $added[] = ['id' => $id, 'content' => $tokens[$id]];
            $vocab = [];
            foreach ($tokens as $id => $t) $vocab[$t] ??= $id;
            return new self(['model' => ['type' => 'SPM', 'vocab' => $vocab, 'scores' => $meta['tokenizer.ggml.scores'] ?? array_fill(0, count($tokens), 0.0),
                'add_space_prefix' => $meta['tokenizer.ggml.add_space_prefix'] ?? true], 'added_tokens' => $added,
                'bos' => ($meta['tokenizer.ggml.add_bos_token'] ?? true) ? ($meta['tokenizer.ggml.bos_token_id'] ?? null) : null]);
        }
        if (($meta['tokenizer.ggml.model'] ?? '') === 'bert') {   /* WordPiece: control tokens (type 3) are special; [CLS] text [SEP] */
            $tokens = $meta['tokenizer.ggml.tokens'];
            $added = [];
            foreach ($meta['tokenizer.ggml.token_type'] ?? [] as $id => $t) if ($t === 3) $added[] = ['id' => $id, 'content' => $tokens[$id]];
            $vocab = [];
            foreach ($tokens as $id => $t) $vocab[$t] ??= $id;
            /* [CLS] and [SEP] as the file names them; newer converters name neither, then the vocabulary's own [CLS] and [SEP] are used (as llama.cpp does); a WordPiece vocabulary without them is refused */
            $cls = $meta['tokenizer.ggml.cls_token_id'] ?? $meta['tokenizer.ggml.bos_token_id'] ?? $vocab['[CLS]'] ?? null;
            $sep = $meta['tokenizer.ggml.seperator_token_id'] ?? $meta['tokenizer.ggml.separator_token_id'] ?? $meta['tokenizer.ggml.eos_token_id'] ?? $vocab['[SEP]'] ?? null;
            if ($cls === null || $sep === null) throw new \RuntimeException('The WordPiece GGUF vocabulary has no ' . ($cls === null ? '[CLS]' : '[SEP]') . ' token and the file names none (tokenizer.ggml.cls_token_id / seperator_token_id): its embeddings cannot be computed correctly');
            return new self(['model' => ['type' => 'WordPiece', 'vocab' => $vocab, 'unk' => $meta['tokenizer.ggml.unknown_token_id'] ?? 100], 'added_tokens' => $added, 'cls' => $cls, 'sep' => $sep]);
        }
        if (($meta['tokenizer.ggml.model'] ?? '') === 'gemma4') {   /* BPE on raw characters (llama.cpp: a BOS is always added, whatever the file says) */
            $tokens = $meta['tokenizer.ggml.tokens'];
            $added = [];
            foreach ($meta['tokenizer.ggml.token_type'] ?? [] as $id => $t) if ($t === 3 || $t === 4) $added[] = ['id' => $id, 'content' => $tokens[$id]];
            return new self(['model' => ['type' => 'BPE', 'raw' => true, 'vocab' => array_flip($tokens), 'merges' => $meta['tokenizer.ggml.merges']], 'added_tokens' => $added,
                'post_processor' => ['type' => 'TemplateProcessing', 'single' => [['SpecialToken' => ['id' => 'BOS']], ['Sequence' => ['id' => 'A']]], 'special_tokens' => ['BOS' => ['ids' => [$meta['tokenizer.ggml.bos_token_id']]]]]]);
        }
        if (($meta['tokenizer.ggml.model'] ?? '') !== 'gpt2') {
            throw new \RuntimeException("Only byte-level BPE GGUF tokenizers (tokenizer.ggml.model gpt2) are supported, not '" . ($meta['tokenizer.ggml.model'] ?? '') . "'");
        }
        $pre = $meta['tokenizer.ggml.pre'] ?? 'default';
        $pre = ['dbrx' => 'llama-bpe', 'smaug-bpe' => 'llama-bpe', 'refact' => 'smollm', 'starcoder' => 'smollm', 'codeshell' => 'smollm'][$pre] ?? $pre;   // (llama.cpp's groups: dbrx is "same as llama3" (Phi-4); refact and starcoder cut digits singly, as smollm (Granite 3 MoE))
        if ($pre === 'pixtral') $pre = 'tekken';   // (Nemotron-H 30B: llama.cpp's tekken, which also takes a word that is a token whole as that token)
        /* llama.cpp: a BOS is added when the file says so (tokenizer.ggml.add_bos_token); without that key only the Llama 3 pre-tokenizer family gets one, the other byte-level BPE vocabularies none */
        $addBos = $meta['tokenizer.ggml.add_bos_token'] ?? in_array($meta['tokenizer.ggml.pre'] ?? 'default', ['llama3', 'llama-v3', 'llama-bpe', 'falcon3', 'falcon-h1', 'pixtral', 'midm-2.0', 'lfm2'], true);
        $ignoreMerges = $pre === 'lfm2' || $pre === 'tekken' || $pre === 'qwen4';   // (llama.cpp: Llama 3's pre-tokenizer, a word that is a token whole is that token)
        if ($pre === 'lfm2') $pre = 'llama-bpe';
        if ($pre === 'qwen4') $pre = 'qwen35';   // (llama.cpp: Qwen 3.5's split pattern, a word that is a token whole is that token)
        $tokens = $meta['tokenizer.ggml.tokens'];
        $types = $meta['tokenizer.ggml.token_type'] ?? [];
        $added = [];
        foreach ($types as $id => $t) if ($t === 3 || $t === 4) $added[] = ['id' => $id, 'content' => $tokens[$id]];
        return new self([
            'model' => ['type' => 'BPE', 'vocab' => array_flip($tokens), 'merges' => $meta['tokenizer.ggml.merges'] ?? [], 'ignore_merges' => $ignoreMerges],
            'added_tokens' => $added,
            'pre_tokenizer' => self::GGUF_PRE[$pre] ?? throw new \RuntimeException("The GGUF pre-tokenizer '$pre' is not known here"),
            'post_processor' => $addBos && isset($meta['tokenizer.ggml.bos_token_id'])   /* a BOS before the text, as the file says (llama.cpp's default without the key: Llama 3 only) */
                ? ['type' => 'TemplateProcessing', 'single' => [['SpecialToken' => ['id' => 'BOS']], ['Sequence' => ['id' => 'A']]], 'special_tokens' => ['BOS' => ['ids' => [$meta['tokenizer.ggml.bos_token_id']]]]]
                : null,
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
        $parts = $this->splitSpecial($text);
        $afterSpecial = true;   /* (SentencePiece: the space prefix goes before the text at the start and after each special token, as llama.cpp puts it) */
        foreach ($parts as $part) {
            if (isset($this->special[$part])) {
                $ids[] = $this->special[$part];
                $afterSpecial = true;
                continue;
            }
            if ($this->wordPieceUnk !== null) {
                foreach ($this->wordPieceWords($part) as $word) array_push($ids, ...$this->wordPiece($word));
                continue;
            }
            if ($this->scores !== null) {
                array_push($ids, ...$this->spm(str_replace(' ', "\u{2581}", ($this->spacePrefix && $afterSpecial ? ' ' : '') . $part)));
                $afterSpecial = false;
                continue;
            }
            if ($this->raw) {
                foreach (preg_split('/([^\n]+|\n+)/u', $part, -1, PREG_SPLIT_DELIM_CAPTURE | PREG_SPLIT_NO_EMPTY) as $word) {
                    if (isset($this->vocab[$word])) { $ids[] = $this->vocab[$word]; continue; }   // (llama.cpp: a run of newlines that is a token)
                    foreach ($this->cache[$word] ??= $this->rawBpe(str_replace(' ', "\u{2581}", $word)) as $id) $ids[] = $id;
                }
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
        if ($this->scores !== null) {   /* SentencePiece: U+2581 is a space, <0xXX> a byte */
            foreach ($ids as $id) {
                $t = $this->tokens[$id] ?? throw new \InvalidArgumentException("Unknown token id $id");
                if (in_array($id, $this->special, true)) { if (!$skipSpecial) $bytes .= $t; continue; }
                $bytes .= preg_match('/^<0x([0-9A-Fa-f]{2})>$/', $t, $m) ? chr(hexdec($m[1])) : str_replace("\u{2581}", ' ', $t);
            }
            return $bytes;
        }
        if ($this->raw) {   /* U+2581 is a space, <0xXX> a byte */
            foreach ($ids as $id) {
                $t = $this->tokens[$id] ?? throw new \InvalidArgumentException("Unknown token id $id");
                if (in_array($id, $this->special, true)) { if (!$skipSpecial) $bytes .= $t; continue; }
                $bytes .= preg_match('/^<0x([0-9A-Fa-f]{2})>$/', $t, $m) ? chr(hexdec($m[1])) : str_replace("\u{2581}", ' ', $t);
            }
            return $bytes;
        }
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

    /**
     * llama.cpp's WPM pre-tokenizer (the text NFD with its accent marks dropped, lower-cased): words are cut at whitespace; punctuation, ASCII symbols and CJK
     * characters are words of their own; control characters and U+FFFD are dropped
     * @return list<string>
     */
    private function wordPieceWords(string $text): array
    {
        $text = \Normalizer::normalize($text, \Normalizer::FORM_D);
        $words = [];
        $word = '';
        foreach (preg_split('//u', $text === false ? '' : $text, -1, PREG_SPLIT_NO_EMPTY) as $ch) {
            if (preg_match('/^[\p{Z}\t\n\r\x0B\f]$/u', $ch)) {
                if ($word !== '') $words[] = $word;
                $word = '';
                continue;
            }
            $cp = \IntlChar::ord($ch);
            if ($cp === 0 || $cp === 0xFFFD || preg_match('/^[\p{C}\p{Mn}]$/u', $ch)) continue;   // (the accents of the NFD text go: llama.cpp's strip_accents)
            $lower = mb_strtolower($ch);
            if (preg_match('/^\p{P}$/u', $ch) || ($cp < 0x7F && preg_match('/^\p{S}$/u', $ch)) || self::cjk($cp)) {
                if ($word !== '') $words[] = $word;
                $words[] = $lower;
                $word = '';
            } else {
                $word .= $lower;
            }
        }
        if ($word !== '') $words[] = $word;
        return $words;
    }

    private static function cjk(int $c): bool
    {
        return ($c >= 0x4E00 && $c <= 0x9FFF) || ($c >= 0x3400 && $c <= 0x4DBF) || ($c >= 0x20000 && $c <= 0x2A6DF) || ($c >= 0x2A700 && $c <= 0x2B73F)
            || ($c >= 0x2B740 && $c <= 0x2B81F) || ($c >= 0x2B920 && $c <= 0x2CEAF) || ($c >= 0xF900 && $c <= 0xFAFF) || ($c >= 0x2F800 && $c <= 0x2FA1F);
    }

    /** the longest-match-first pieces of a word ("▁" before the first), or the unknown token alone when some part has none @return list<int> */
    private function wordPiece(string $word): array
    {
        $cs = preg_split('//u', "\u{2581}" . $word, -1, PREG_SPLIT_NO_EMPTY);
        $n = count($cs);
        $ids = [];
        for ($i = 0; $i < $n;) {
            $found = null;
            for ($j = $n; $j > $i; $j--) {
                if (isset($this->vocab[$p = implode('', array_slice($cs, $i, $j - $i))])) { $found = [$this->vocab[$p], $j]; break; }
            }
            if ($found === null) return [$this->wordPieceUnk];
            $ids[] = $found[0];
            $i = $found[1];
        }
        return $ids;
    }

    public function id(string $token): int
    {
        return $this->special[$token] ?? $this->vocab[$token] ?? throw new \OutOfBoundsException("No token '$token'");
    }

    private function indexSpecial(): void
    {
        $this->specialByFirst = [];
        foreach (array_keys($this->special) as $t) if ($t !== '') $this->specialByFirst[$t[0]][] = (string)$t;
        foreach ($this->specialByFirst as &$l) usort($l, fn($a, $b) => strlen($b) <=> strlen($a));
    }

    /** @return list<string> the text cut at the special tokens (each one a part of its own), the longest match first, left to right */
    private function splitSpecial(string $text): array
    {
        if (!$this->specialByFirst) return $text === '' ? [] : [$text];
        $parts = [];
        $start = 0;
        $n = strlen($text);
        for ($i = 0; $i < $n; $i++) {
            foreach ($this->specialByFirst[$text[$i]] ?? [] as $t) {
                if (substr_compare($text, $t, $i, strlen($t)) !== 0) continue;
                if ($i > $start) $parts[] = substr($text, $start, $i - $start);
                $parts[] = $t;
                $i += strlen($t) - 1;
                $start = $i + 1;
                break;
            }
        }
        if ($start < $n) $parts[] = substr($text, $start);
        return $parts;
    }

    /**
     * SentencePiece BPE as llama.cpp's llm_tokenizer_spm does it: the characters merged pairwise, the pair whose token has the highest score first
     * (the leftmost of equal ones); a piece that is no token is split back along the merge that made it, and down to bytes (<0xXX>).
     *
     * @return list<int>
     */
    private function spm(string $text): array
    {
        $sym = preg_split('//u', $text, -1, PREG_SPLIT_NO_EMPTY);
        $n = count($sym);
        if ($n === 0) return [];
        $prev = range(-1, $n - 2); $next = range(1, $n); $next[$n - 1] = -1;
        $heap = new \SplPriorityQueue();
        $heap->setExtractFlags(\SplPriorityQueue::EXTR_DATA);
        $rev = [];
        $add = function (int $l, int $r) use (&$sym, &$heap, &$rev) {
            if ($l < 0 || $r < 0) return;
            $t = $sym[$l] . $sym[$r];
            if (!isset($this->vocab[$t])) return;
            $heap->insert([$l, $r, strlen($sym[$l]), strlen($sym[$r])], [$this->scores[$this->vocab[$t]], -$l]);
            $rev[$t] = [$sym[$l], $sym[$r]];
        };
        for ($i = 1; $i < $n; $i++) $add($i - 1, $i);
        while (!$heap->isEmpty()) {
            [$l, $r, $ll, $lr] = $heap->extract();
            if ($sym[$l] === '' || $sym[$r] === '' || strlen($sym[$l]) !== $ll || strlen($sym[$r]) !== $lr || $next[$l] !== $r) continue;
            $sym[$l] .= $sym[$r];
            $sym[$r] = '';
            $next[$l] = $next[$r];
            if ($next[$r] >= 0) $prev[$next[$r]] = $l;
            $add($prev[$l], $l);
            $add($l, $next[$l]);
        }
        $out = [];
        $emit = function (string $s) use (&$emit, &$out, $rev) {
            if (isset($this->vocab[$s])) { $out[] = $this->vocab[$s]; return; }
            if (isset($rev[$s])) { $emit($rev[$s][0]); $emit($rev[$s][1]); return; }
            foreach (str_split($s) as $b) $out[] = $this->vocab[sprintf('<0x%02X>', ord($b))] ?? throw new \RuntimeException('No byte token for ' . bin2hex($b));
        };
        for ($i = 0; $i >= 0; $i = $next[$i]) $emit($sym[$i]);
        return $out;
    }

    /** @return list<int> */
    /** @return list<int> the BPE of text taken as its UTF-8 characters (the "gemma4" vocabulary); a symbol that is no token is its bytes' <0xXX> tokens */
    private function rawBpe(string $word): array
    {
        return $this->bpe($word, preg_split('//u', $word, -1, PREG_SPLIT_NO_EMPTY));
    }

    private function bpe(string $word, ?array $chars = null): array
    {
        $symbols = $chars ?? [];
        if ($chars === null) foreach (str_split($word) as $byte) {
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
        $ids = [];
        foreach ($symbols as $s) {
            if (isset($this->vocab[$s])) { $ids[] = $this->vocab[$s]; continue; }
            if ($chars !== null) foreach (str_split($s) as $b) $ids[] = $this->vocab[sprintf('<0x%02X>', ord($b))] ?? throw new \RuntimeException('No byte token for ' . bin2hex($b));
            else $ids[] = $this->vocab[$s];
        }
        return $ids;
    }
}
