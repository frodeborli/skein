<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * GGUF export, the proof: a LoRA-trained Llama (lora_train.php's adapter) merged into the base weights and written as GGUF (Skein\gguf\export())
 * in BF16, Q8_0 and Q4_K; then
 *   (a) llama.cpp loads each file and decodes greedily (tools/gguf/llama-greedy.c, built against the llama.cpp of the ggml plugin; per device: the
 *       CPU, or NGL=99 with only that GPU visible) and Skein decodes the same file on ggml on the same device (numerics "llama.cpp" for the quantised
 *       ones, as llama.cpp multiplies): the same tokens (or a near-tie of llama.cpp's logits, greedy_agrees());
 *   (b) Skein loads its own BF16 file back: the same tokens as the merged model from the safetensors weights, on the same backend.
 * Run: php -d extension=... gguf_roundtrip.php <model dir> <out dir of lora_torch.py> <adapter .safetensors> <work dir> <llama-greedy> [n tokens] [ggml device ...]
 * (SKEIN_GGUF_REUSE=1: the files of an earlier run)
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\DType;
use Skein\models\Generator;
use Skein\train\Lora;

[$_, $dir, $out, $adapter, $work, $greedy] = $argv;
$n = (int)($argv[6] ?? 48);
$devs = array_slice($argv, 7) ?: ['ggml-cpu:0', 'ggml-cuda:0', 'ggml-vulkan:0'];
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$base = Skein\models\load($dir);
$lora = new Lora($base->weights, explode(',', $cfg['targets']), $cfg['rank'], (float)$cfg['alpha']);
$lora->fromPeft($adapter);
$merged = $base->weights->withTensors($lora->merged($lora->values));

$files = [];
foreach (['bf16', 'q8_0', 'q4_k'] as $type) {
    $f = "$work/merged-$type.gguf";
    $files[$type] = $f;
    if (getenv('SKEIN_GGUF_REUSE') && is_file($f)) continue;
    $t0 = microtime(true);
    Skein\gguf\export($merged, $dir, $f, $type, 'Llama 3.2 1B + LoRA (Skein)');
    printf("export %s: %.0f MB in %.1f s\n", $type, filesize($f) / 1e6, microtime(true) - $t0);
}

$decode = function (Skein\models\CausalLM $m, array $prompt, int $n, string $dev): array {
    $g = new Generator($m, count($prompt) + $n + 8, ['backend' => 'ggml', 'device' => $dev]);
    $got = [];
    foreach ($g->generate($prompt, $n) as $id) $got[] = $id;
    return $got;
};
$llama = function (string $f, string $dev) use ($greedy, $n): array {
    $env = match (true) { str_contains($dev, 'cuda') => 'NGL=99 GGML_VK_VISIBLE_DEVICES=', str_contains($dev, 'vulkan') => 'NGL=99 CUDA_VISIBLE_DEVICES=', default => 'NGL=0' };
    $text = "<|begin_of_text|>ROMEO:\n";
    return json_decode((string)shell_exec("$env " . escapeshellarg($greedy) . ' ' . escapeshellarg($f) . " $n " . escapeshellarg($text) . ' 2>/dev/null'), true)
        ?? throw new RuntimeException("llama-greedy failed on $f ($dev)");
};
$tok = Skein\tokenizers\load($dir);
$fail = 0;
foreach ($files as $type => $f) {
    $m = Skein\models\load($f, DType::Float32, $type === 'bf16' ? 'exact' : 'llama.cpp');
    foreach ($devs as $dev) {
        $o = $llama($f, $dev);
        $want = array_column($o['ids'], 0);
        if ($type === 'bf16' && $dev === $devs[0]) printf("prompt: llama.cpp %s, Skein's tokenizer %s\n", json_encode($o['prompt']), json_encode($tok->encode("ROMEO:\n", true)));
        $got = $decode($m, $o['prompt'], $n, $dev);
        $why = Skein\models\internal\greedy_agrees($got, $want, array_column($o['ids'], 3), array_column($o['ids'], 2), DType::Float32);
        printf("(a) %s on %s: llama.cpp vs Skein on the same file: %s\n", $type, $dev, $got === $want ? "identical ($n tokens)" : ($why === null ? 'agrees (a near-tie)' : "differs: $why"));
        $fail += $got !== $want && $why !== null;
        if ($type === 'bf16') {
            if ($dev === $devs[0]) echo '    ', json_encode($tok->decode($want)), "\n";
            $ref = $decode(new Skein\models\Llama($merged, Skein\models\internal\config($dir)), $o['prompt'], $n, $dev);
            printf("(b) bf16 on %s: Skein's own GGUF vs the merged safetensors weights: %s\n", $dev, $got === $ref ? "identical ($n tokens)" : 'differ: ' . json_encode([$got, $ref]));
            $fail += $got !== $ref;
        }
    }
}
exit($fail ? 1 : 0);
