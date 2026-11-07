<?php
/* models from the public GGUF mirrors (SKEIN_GGUF_MODELS: a directory with the files the tests name; each test skips without its file) */

t('gguf: Gemma 3 refuses a context beyond its sliding window (the window is not applied)', function () {
    $f = (getenv('SKEIN_GGUF_MODELS') ?: '') . '/google_gemma-3-1b-it-Q8_0.gguf';
    if (!is_file($f)) { echo "     (skipped: set SKEIN_GGUF_MODELS to a directory with google_gemma-3-1b-it-Q8_0.gguf)\n"; return; }
    $m = Skein\models\load($f, Buffers\DType::Float32);
    $m->step(512);
    try { $m->step(513); check(false, 'a context of 513 was accepted'); } catch (LengthException $e) { check(str_contains($e->getMessage(), '512'), $e->getMessage()); }
});
