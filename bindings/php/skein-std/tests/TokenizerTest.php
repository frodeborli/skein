<?php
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
