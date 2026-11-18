<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\models\Generator;

/*
 * GGUF files (SKEIN_GGUF_DIR: SmolLM2-135M as smol-F16.gguf, smol-Q8_0.gguf, smol-Q4_0.gguf, smol-Q4_1.gguf and smol-Q4_K.gguf, made with llama-quantize --pure;
 * the Q4_K one has Q5_0 where a row is not a whole number of 256-blocks) against llama.cpp's greedy decoding on the CPU (SKEIN_LLAMA_GREEDY: tools/gguf/llama-greedy.c).
 *
 * The numerics differ by definition: skein multiplies by the dequantised weight (llama.cpp's to_float(), bit for bit) in the compute dtype; llama.cpp's CPU quantises the
 * activation too (to Q8_0 or Q8_K blocks) for its integer dot products. The logits differ by up to about 1.5 % of the top logit in these runs, so the tokens agree up to
 * the first step where the two best logits are within 2 % of the top one in either run, and there the two runs pick the two of them the other way round.
 */
if (!getenv('SKEIN_GGUF_DIR') || !getenv('SKEIN_LLAMA_GREEDY')) {
    t('gguf: (skipped: SKEIN_GGUF_DIR and SKEIN_LLAMA_GREEDY not set)', fn() => null);
    return;
}

function gguf_steps(string $file, int $n, string $prompt): array
{
    $model = Skein\models\load($file, DType::Float32, project: P());
    $tok = Skein\tokenizers\load($file);
    $p = $tok->encode($prompt);
    $gen = new Generator($model, 64, ['backend' => 'reference']);
    $gen->feed(array_slice($p, 0, -1));
    $last = end($p);
    $steps = [];
    for ($k = 0; $k < $n; $k++) {
        $gen->step($last, true);
        $l = $gen->logits()->jsonSerialize()[0];
        arsort($l);
        $top = array_slice($l, 0, 2, true);
        [$b, $s] = array_keys($top);
        $steps[] = [$b, $s, $top[$b], $top[$b] - $top[$s]];
        $last = $b;
    }
    return [$p, $steps];
}

foreach (['F16', 'Q8_0', 'Q4_0', 'Q4_1', 'Q4_K'] as $q) {
    t("gguf $q: the tokenizer and greedy decoding agree with llama.cpp on the CPU (up to a near-tie of the activation quantisation)", function () use ($q) {
        $file = getenv('SKEIN_GGUF_DIR') . "/smol-$q.gguf";
        if (!is_file($file)) { echo "     (skipped: no $file)\n"; return; }
        $prompt = 'The capital of France is';
        $ll = json_decode((string)shell_exec(escapeshellarg(getenv('SKEIN_LLAMA_GREEDY')) . ' ' . escapeshellarg($file) . ' 6 ' . escapeshellarg($prompt) . ' 2>/dev/null'), true);
        check(is_array($ll), 'llama-greedy gave no result');
        [$p, $ours] = gguf_steps($file, 6, $prompt);
        check($p === $ll['prompt'], 'prompt tokens: ' . json_encode($p) . ' against ' . json_encode($ll['prompt']));
        foreach ($ours as $k => [$b, $s, $top, $gap]) {
            [$lb, $ls, $ltop, $lgap] = $ll['ids'][$k];
            if ($b === $lb) continue;
            $near = $s === $lb && $ls === $b && min($gap / abs($top), $lgap / abs($ltop)) < 0.02;
            check($near, "step $k: $b (second $s, gap $gap) against llama.cpp's $lb (second $ls, gap $lgap): not a near-tie");
            echo "     $q: the same up to step $k, a near-tie there (gaps $gap and $lgap of " . round($top, 2) . ")\n";
            return;
        }
    });
}
