<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\models\load;

require_once __DIR__ . '/flat.inc';

$flatTargets = ['reference', 'ggml-cpu:0'];   // (ggml-cuda: the plugin's own kernels of the flat forms: varlen attention, the slot kernels of the gated delta rule and the convolution)
if (in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) $flatTargets[] = 'ggml-cuda:0';
foreach ($flatTargets as $backend) {
    t("flat batch (compiler 4, item 1+4): llama-tiny's flat decoder of two sequences (7 and 3 prompt tokens, then three decode steps together) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);
        check($d <= 1e-5, sprintf('largest difference %.2e', $d));
    });
    t("flat batch (compiler 4, item 1+4): the padding rows point at the pools' spare row; pointed at a real sequence's slot, their unchanged write-back undoes that sequence's own (its logits go wrong), on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $set = $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [];
        $spare = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, null, $set);
        $bad = flat_against_slots(__DIR__ . '/data/llama-tiny', $p, 1, $set);
        check($spare <= 1e-5 && $bad > 1e-2, sprintf('spare row %.2e, at slot 1 %.2e', $spare, $bad));
    });
    t("flat batch (compiler 4, item 1+4): qwen3_5-tiny's flat decoder (gated delta rule, short convolution and attention layers over the flat batch) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
        $d = flat_against_slots(__DIR__ . '/data/qwen3_5-tiny', $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : []);   // (ggml: Float32 products, as ModelsTest's mload())
        check($d <= 1e-4, sprintf('largest difference %.2e', $d));
    });
    t("flat batch (compiler 4, item 1+4): a tiny Gemma 3's flat decoder (local layers with a sliding window of 4, a global one, the sandwich norms) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gemma3-' . getmypid() . '.gguf';
        gemma3_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny Gemma 4's flat decoder (sliding and global layers of two head widths, a layer reading an earlier one's keys and values, per-layer embeddings) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gemma4-' . getmypid() . '.gguf';
        gemma4_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny gpt-oss's flat decoder (attention sinks, a sliding window of 4 on every other layer, biases, the chosen experts of each token) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-gptoss-' . getmypid() . '.gguf';
        gptoss_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny LFM3's flat decoder (short convolutions read in each token's own sequence, gated sliding and global attention) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-lfm3-' . getmypid() . '.gguf';
        lfm3_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
    t("flat batch (compiler 4, item 1+4): a tiny Nemotron-H's flat decoder (Mamba2 mixers whose convolution and state space scan read each token's own sequence, attention, an MLP) gives each sequence the logits its own slot decoder gives on the reference backend, on $backend", function () use ($backend) {
        $f = sys_get_temp_dir() . '/flat-nemotronh-' . getmypid() . '.gguf';
        nemotronh_tiny($f);
        try {
            $p = $backend === 'reference' ? Skein\internal\reference() : new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
            $d = flat_against_slots($f, $p, null, $backend !== 'reference' ? ['matmulPrecision' => 'high'] : [], DType::Float32);
            check($d <= 1e-4, sprintf('largest difference %.2e', $d));
        } finally {
            @unlink($f);
        }
    });
}

// (compiler 4, item 1+4) every builder with a flat decoder through a Generator of slot pools: sequences that come together share the flat batch's
// passes (prompts and decode steps in one run) and each gets the tokens of its own run on a Generator without slots
$flatModels = ['llama-tiny' => fn() => __DIR__ . '/data/llama-tiny', 'qwen3_5-tiny' => fn() => __DIR__ . '/data/qwen3_5-tiny', 'gemma3' => 'gemma3_tiny', 'gemma4' => 'gemma4_tiny',
    'gpt-oss' => 'gptoss_tiny', 'lfm3' => 'lfm3_tiny', 'nemotron-h' => 'nemotronh_tiny'];
t("flat batch (compiler 4, item 1+4): a Generator of 3 slots over each builder's flat decoder (" . implode(', ', array_keys($flatModels)) . "), on ggml-cpu: 4 sequences of 2 to 11 prompt tokens at once (the fourth waits for a slot) share passes, and each gets the tokens of its run alone", function () use ($flatModels) {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $opts = ['backend' => 'ggml', 'device' => 'ggml-cpu:0'];
    foreach ($flatModels as $name => $make) {
        $f = null;
        if (is_string($make)) { $f = sys_get_temp_dir() . "/flat-gen-$name-" . getmypid() . '.gguf'; $make($f); $dir = $f; } else $dir = $make();
        try {
            $v = load($dir, DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->vocabSize();
            $prompts = array_map(fn($k) => array_map(fn($i) => (3 + 7 * $i + 13 * $k) % $v, range(0, [2, 11, 5, 8][$k] - 1)), range(0, 3));
            $solo = new Skein\models\Generator(load($dir, DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0'])), 64, $opts);
            $want = [];
            foreach ($prompts as $k => $pr) { $solo->reset(); $want[$k] = iterator_to_array($solo->generate($pr, 5), false); }
            $g = new Skein\models\Generator(load($dir, DType::Float32, project: new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']), slots: 3), 64, $opts);
            $got = flat_fibers(array_map(fn($pr) => fn() => iterator_to_array($g->generate($pr, 5), false), $prompts));
            $fl = $g->stats()['flat'] ?? null;
            check($fl !== null && $fl['coalesced_passes'] > 0, "$name: the flat batch's passes of several sequences: " . json_encode($fl));
            foreach ($got as $k => $tk) check($tk === $want[$k], "$name: sequence $k " . json_encode($tk) . ', alone ' . json_encode($want[$k]));
        } finally {
            if ($f) @unlink($f);
        }
    }
});
