<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* the embedding encoders (bert, nomic-bert): the WordPiece tokenizer and, with a model file, the embeddings against llama.cpp's */

t('encoder: the WordPiece tokenizer cuts as llama.cpp does (lower case, accents dropped, punctuation and CJK alone, longest piece first, an unknown word whole)', function () {
    $vocab = ['[PAD]' => 0, '[UNK]' => 1, '[CLS]' => 2, '[SEP]' => 3, "\u{2581}the" => 4, "\u{2581}un" => 5, 'able' => 6, "\u{2581}cafe" => 7, "\u{2581}," => 8, "\u{2581}\u{65e5}" => 9, "\u{2581}\u{672c}" => 10, "\u{2581}a" => 11];
    $tk = new Skein\tokenizers\Tokenizer(['model' => ['type' => 'WordPiece', 'vocab' => $vocab, 'unk' => 1], 'added_tokens' => [['id' => 3, 'content' => '[SEP]']], 'cls' => 2, 'sep' => 3]);
    check($tk->encode('The unable', true) === [2, 4, 5, 6, 3], 'the unable: ' . json_encode($tk->encode('The unable', true)));
    check($tk->encode('Caf' . "\u{e9}", false) === [7], 'accents dropped: ' . json_encode($tk->encode('Caf' . "\u{e9}")));
    check($tk->encode('a,the') === [11, 8, 4], 'punctuation is a word of its own: ' . json_encode($tk->encode('a,the')));
    check($tk->encode("\u{65e5}\u{672c}") === [9, 10], 'CJK characters are words of their own');
    check($tk->encode('the zzz a') === [4, 1, 11], 'an unknown word is one unknown token: ' . json_encode($tk->encode('the zzz a')));
    check($tk->encode('a [SEP] a') === [11, 3, 11], 'a control token in the text is the token');
});

t('encoder: all-MiniLM (bert, mean pooling) embeds as llama.cpp does (cosine 0.99999 and above)', function () {
    $f = (getenv('SKEIN_EMBED_MODELS') ?: '') . '/all-minilm-22m.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with all-minilm-22m.gguf, Ollama's all-minilm:22m)\n"; return; }
    $e = Skein\models\encoder($f, ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cpu:0']);
    foreach (json_decode(file_get_contents(__DIR__ . '/data/embeddings-minilm.json'), true)['items'] as $i) {
        $v = $e->embed($i['text']);
        $dot = 0; $n = 0;
        foreach ($v as $k => $a) { $dot += $a * $i['embedding'][$k]; $n += $a * $a; }
        check(abs($n - 1) < 1e-4, 'normalised');
        check($dot > 0.99999, sprintf('cosine %.7f for %s', $dot, json_encode($i['text'])));
    }
});

t('encoder: Qwen3-Embedding 0.6B (a qwen3 decoder with last-token pooling) embeds as llama.cpp does (cosine 0.999 and above)', function () {
    $f = (getenv('SKEIN_EMBED_MODELS') ?: '') . '/qwen3-embedding-0.6b.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with qwen3-embedding-0.6b.gguf, Ollama's qwen3-embedding:0.6b)\n"; return; }
    $e = Skein\models\decoder_embedder($f, ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cpu:0']);
    foreach (json_decode(file_get_contents(__DIR__ . '/data/embeddings-qwen3.json'), true)['items'] as $i) {
        $v = $e->embed($i['text']);
        $dot = 0;
        foreach ($v as $k => $a) $dot += $a * $i['embedding'][$k];
        check($dot > 0.999, sprintf('cosine %.7f for %s', $dot, json_encode($i['text'])));
    }
});

t('encoder: embed() on a ggml device moves the result to the host itself (regression #8: "its memory is not host accessible"); an encoder and a decoder embedder', function () {
    $d = getenv('SKEIN_EMBED_MODELS') ?: '';
    if (!is_file("$d/all-MiniLM-L6-v2.F16.gguf")) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with all-MiniLM-L6-v2.F16.gguf and Qwen3-Embedding-0.6B-Q8_0.gguf)\n"; return; }
    $o = ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cpu:0'];
    $v = Skein\models\encoder("$d/all-MiniLM-L6-v2.F16.gguf", $o)->embed('Hello');
    check(count($v) === 384 && abs(array_sum(array_map(fn($x) => $x * $x, $v)) - 1) < 1e-4, 'MiniLM: 384 floats, unit norm');
    if (!is_file("$d/Qwen3-Embedding-0.6B-Q8_0.gguf")) return;
    $v = Skein\models\decoder_embedder("$d/Qwen3-Embedding-0.6B-Q8_0.gguf", $o)->embed('Hello');
    check(count($v) === 1024 && abs(array_sum(array_map(fn($x) => $x * $x, $v)) - 1) < 1e-4, 'Qwen3-Embedding: 1024 floats, unit norm');
});

t('encoder: a WordPiece GGUF that names no [CLS] (bge-small, newer converter) encodes with the vocabulary\'s [CLS] and [SEP] (regression #9)', function () {
    $f = (getenv('SKEIN_EMBED_MODELS') ?: '') . '/bge-small-en-v1.5-q8_0.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with bge-small-en-v1.5-q8_0.gguf)\n"; return; }
    $ids = (new Skein\gguf\Weights($f))->tokenizer()->encode('Hello world', true);
    check($ids === [101, 7592, 2088, 102], json_encode($ids));
});

/* (issue #22, regression) an Encoder that has embedded, dropped with its Weights, lets its file go: its graph ran through compute() alone, and
 * libskein's plan cache kept the plan and what it was made of (the file's tensors, their Float32 copies): 89 MB a cycle for MiniLM-L6. Seen here
 * by the file's mappings in /proc/self/maps. A DecoderEmbedder alike (Qwen3-Embedding) */
t('encoder: an Encoder or a DecoderEmbedder that embedded, dropped with its weights, lets its file go (no cached plan holds it: regression #22)', function () {
    $d = getenv('SKEIN_EMBED_MODELS') ?: '';
    if (!is_file("$d/all-MiniLM-L6-v2.F16.gguf") || !is_readable('/proc/self/maps')) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with all-MiniLM-L6-v2.F16.gguf; Linux)\n"; return; }
    $o = ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cpu:0'];
    foreach (['all-MiniLM-L6-v2.F16.gguf' => 'encoder', 'Qwen3-Embedding-0.6B-Q8_0.gguf' => 'decoder_embedder'] as $file => $make) {
        $f = realpath("$d/$file");
        if ($f === false) continue;
        $maps = fn() => count(array_filter(file('/proc/self/maps'), fn($l) => str_contains($l, $f)));
        $e = ("Skein\\models\\$make")($f, $o);
        $e->embed('Hello world');
        $held = $maps();
        unset($e);
        gc_collect_cycles();
        check($held > 0 && $maps() === 0, "$file: mapped $held times while it embeds, " . $maps() . ' times after it is dropped');
    }
});

/* (issue #17, regression) a DecoderEmbedder keeps a graph per bucket of prompt lengths (16, 24, 32, 48 ...), not one per length without a bound;
 * a prompt is padded to its bucket, after its tokens, which the causal attention keeps out of its rows: the embedding is the one of the prompt alone */
t('encoder: a DecoderEmbedder\'s graphs are by bucket of prompt lengths (prompts of 1 to 40 words: 4 graphs), the padded embedding the prompt\'s own (regression #17)', function () {
    $f = (getenv('SKEIN_EMBED_MODELS') ?: '') . '/Qwen3-Embedding-0.6B-Q8_0.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with Qwen3-Embedding-0.6B-Q8_0.gguf)\n"; return; }
    check(array_map([Skein\models\DecoderEmbedder::class, 'bucket'], [1, 16, 17, 24, 25, 33, 49, 97, 200]) === [16, 16, 24, 24, 32, 48, 64, 128, 256], 'the buckets');
    $model = Skein\models\load($f);
    $e = new Skein\models\DecoderEmbedder($model, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $words = explode(' ', 'the history of the hanseatic league begins in the twelfth century when merchants of lubeck and other towns on the baltic coast joined to protect their trade routes and markets across northern europe for three hundred years');
    $lens = [];
    foreach (range(1, 40) as $n) { $text = implode(' ', array_slice($words, 0, $n)); $v = $e->embed($text); $lens[count($e->tokenizer->encode($text, true))] = $v; }
    $graphs = (new ReflectionProperty($e, 'graphs'))->getValue($e);
    check(count($lens) >= 30 && count($graphs) <= 4, count($lens) . ' prompt lengths, ' . count($graphs) . ' graphs (' . implode(', ', array_keys($graphs)) . ')');
    $text = implode(' ', array_slice($words, 0, 7));   // the same prompt through a graph of its own length (no padding)
    $ids = $e->tokenizer->encode($text, true);
    if ($model->weights->file->metadata['tokenizer.ggml.add_eos_token'] ?? false) $ids[] = (int)$model->weights->file->metadata['tokenizer.ggml.eos_token_id'];
    $h = (new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($model->forward(count($ids))->withTaps(['norm']), ['tokens' => Buffers\Buffer::fromString(pack('q*', ...$ids))->view(Buffers\DType::Int64, [count($ids)])], 'norm')[0]->toArray();
    $last = (is_array($h[0][0] ?? null) ? $h[0] : $h)[count($ids) - 1];
    $n = sqrt(array_sum(array_map(fn($x) => $x * $x, $last)));
    $got = $e->embed($text);
    $d = max(array_map(fn($a, $b) => abs($a / $n - $b), $last, $got));
    check($d < 1e-4, "the padded prompt's embedding is the prompt's own (largest difference $d)");
});

/* (issue #17, regression) an Encoder's embed() makes a plan per bucket of text lengths, not one per length (MiniLM-L6 on ggml-cpu: 500 lengths
 * took 500 plans, 1.9 MB each); the padding's keys masked, so the embedding is the one of the text alone (graph(), its own length) */
t('encoder: an Encoder\'s embed() runs texts of 1 to 60 words in a plan per bucket of lengths, each embedding the text\'s own (regression #17)', function () {
    $f = (getenv('SKEIN_EMBED_MODELS') ?: '') . '/all-MiniLM-L6-v2.F16.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_EMBED_MODELS to a directory with all-MiniLM-L6-v2.F16.gguf)\n"; return; }
    $e = Skein\models\encoder($f, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $own = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    $worst = 0.0;
    foreach (range(1, 60) as $n) {
        $text = implode(' ', array_map(fn($i) => ['apple', 'river', 'stone', 'cloud', 'music'][$i % 5], range(1, $n)));
        $v = $e->embed($text);
        if ($n % 7 === 0) {
            $ids = $e->tokenizer->encode($text, true);
            $w = $own->compute($e->graph(), ['tokens' => Buffers\Buffer::fromString(pack('q*', ...$ids))->view(Buffers\DType::Int64, [count($ids)])], 'embedding')[0]->toArray();
            $worst = max($worst, max(array_map(fn($a, $b) => abs($a - $b), $v, $w)));
        }
    }
    $plans = count((new ReflectionProperty($e, 'project'))->getValue($e)->stats((fn() => $this->paddedGraph())->call($e))['plans'] ?? []);
    check($plans <= 5, "60 lengths (3 to 62 tokens), $plans plans (16, 24, 32, 48, 64)");
    check($worst < 1e-5, "the padded embeddings are the texts' own (largest difference $worst)");
});
