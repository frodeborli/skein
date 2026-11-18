<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* GGUF export (Skein\gguf\export(), save()): the tiny Llama written as GGUF and loaded back. The proof against llama.cpp (its converter's
 * metadata and bytes, llama-quantize's blocks, llama.cpp's greedy tokens) is tests/tools/gguf_roundtrip.php and gguf_compare.py: they need the real model. */

t('gguf: the tiny Llama exported (F32, query and key permuted to llama.cpp\'s rotary layout) and loaded back matches transformers (logits within 2e-4, every greedy token); the metadata typed as llama.cpp reads it', function () {
    $dir = __DIR__ . '/data/llama-tiny';
    $f = sys_get_temp_dir() . '/skein-tiny-' . getmypid() . '.gguf';
    Skein\gguf\export(new Skein\safetensors\Weights($dir), $dir, $f, 'f32');
    try {
        $g = new Skein\gguf\GgufFile($f);
        check($g->metadata['general.architecture'] === 'llama' && $g->metadata['llama.block_count'] === 2 && $g->metadata['llama.attention.head_count_kv'] === 2
            && abs($g->metadata['llama.attention.layer_norm_rms_epsilon'] - 1e-5) < 1e-12 && $g->metadata['general.file_type'] === 0, 'metadata');
        check(!isset($g->tensors['output.weight']) && $g->tensors['blk.0.attn_q.weight']['shape'] === [64, 64] && $g->tensors['blk.1.attn_k.weight']['typeName'] === 'F32', 'tensors');
        $exp = json_decode(file_get_contents("$dir/expected.json"), true);
        $gen = new Skein\models\Generator(Skein\models\load($f, project: P()), 16, ['backend' => 'reference']);
        $greedy = [];
        foreach ($exp['tokens'] as $i => $tk) if ($i === count($exp['tokens']) - 1) $gen->step($tk, true); else $greedy[] = $gen->step($tk);
        $logits = flat($gen->logits());
        close($logits, $exp['last_logits'], 2e-4, 'last logits');
        check($greedy === array_slice($exp['argmax'], 0, count($greedy)), 'greedy ' . json_encode($greedy));
    } finally {
        @unlink($f);
    }
});
