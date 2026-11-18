<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use function Skein\tokenizers\load;

function tokenizer_corpus(string $dir, string $corpus): void
{
    $tk = load($dir);
    foreach (json_decode(file_get_contents(__DIR__ . "/data/$corpus.json"), true) as $i => $c) {
        $ids = $tk->encode($c['text']);
        check($ids === $c['ids'], "$corpus text $i " . json_encode($c['text']) . ": got " . json_encode($ids) . ' want ' . json_encode($c['ids']));
        $want = $corpus === 'corpus-qwen35' ? Normalizer::normalize($c['text'], Normalizer::NFC) : $c['text'];   // the normalizer is part of encoding
        check($tk->decode($ids) === $want, "$corpus text $i does not decode back");
    }
}

t('tokenizer: Qwen3.5 (Split regex + ByteLevel, NFC) agrees with Hugging Face on the corpus', function () {
    $d = getenv('QWEN35_DIR') ?: '';
    if (!is_file("$d/tokenizer.json")) { echo "     (skipped: set QWEN35_DIR)\n"; return; }
    tokenizer_corpus($d, 'corpus-qwen35');
});

t('tokenizer: SmolLM2 (Digits + ByteLevel) agrees with Hugging Face on the corpus', function () {
    $d = getenv('SMOL_DIR') ?: '';
    if (!is_file("$d/tokenizer.json")) { echo "     (skipped: set SMOL_DIR)\n"; return; }
    tokenizer_corpus($d, 'corpus-smollm2');
});

t('tokenizer: GGUF vocabularies (byte-level BPE: Llama 3, Qwen3; SentencePiece: Gemma 3, Mistral, Phi-3.5) agree with llama.cpp on the corpus', function () {
    $dir = getenv('SKEIN_GGUF_MODELS') ?: '';
    $want = json_decode(file_get_contents(__DIR__ . '/data/gguf-tokens.json'), true);   // llama-tokenize --ids, the special tokens parsed, BOS as the file says
    $n = 0;
    foreach ($want as $file => $cases) {
        if (!is_file("$dir/$file")) continue;
        $tk = (new Skein\gguf\Weights("$dir/$file"))->tokenizer();
        foreach ($cases as $text => $ids) {
            $got = $tk->encode((string)$text, true);
            check($got === $ids, "$file " . json_encode($text) . ': got ' . json_encode($got) . ' want ' . json_encode($ids));
            $n++;
        }
    }
    if (!$n) echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with the files of tests/data/gguf-tokens.json)\n";
});

t('tokenizer: a model directory without tokenizer.json is a RuntimeException that says so (regression: a warning, then JsonException "Syntax error")', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    try { Skein\tokenizers\load($dir); throw new LogicException('no error'); }
    catch (RuntimeException $e) { check($e->getMessage() === "No tokenizer file '$dir/tokenizer.json': the model directory has no tokenizer.json", $e->getMessage()); }
});
