<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Generates text with a model directory (config.json + safetensors + tokenizer.json): Llama-family and Qwen3.5 models, dense or 4-bit quantised.
 *
 *   php examples/generate.php <model-dir> "prompt" [--tokens=50] [--dtype=float32|float16|bfloat16] [--device=ggml-cuda:0] [--maxlen=2048]
 *                             [--temperature=0.7 --top-p=0.9 --top-k=40 --seed=1] [--ids] [--embed-on-host] [--chat] [--prefill=16]
 *
 * --device picks the ggml device (default: the first one the ggml plugin has, else the reference backend on the CPU), --embed-on-host (deprecated:
 * the Generator's embedInGraph) looks the embedding rows up in PHP; every table only looked up in stays in host memory without it, --prefill the prompt tokens per run (default 512). Needs ext-buffers, ext-skein and, for speed, libskein's ggml plugin.
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\DType;

$opts = ['tokens' => 50, 'dtype' => 'float32', 'maxlen' => 2048, 'device' => null, 'ids' => false, 'embed-on-host' => false, 'chat' => false, 'temperature' => 0, 'top-p' => 1.0, 'top-k' => 0, 'seed' => null, 'prefill' => 0];
$pos = [];
foreach (array_slice($argv, 1) as $a) {
    if (preg_match('/^--([a-z-]+)=(.*)$/', $a, $m)) {
        $opts[$m[1]] = $m[2];
    } elseif (str_starts_with($a, '--')) {
        $opts[substr($a, 2)] = true;
    } else {
        $pos[] = $a;
    }
}
if (count($pos) < 2) {
    fwrite(STDERR, "usage: php examples/generate.php <model-dir> \"prompt\" [options]\n");
    exit(2);
}
[$dir, $prompt] = $pos;
$dtype = match ($opts['dtype']) { 'float32' => DType::Float32, 'float16' => DType::Float16, 'bfloat16' => DType::BFloat16 };
if ($opts['chat']) {
    $prompt = "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n";
}
$t0 = microtime(true);
$model = Skein\models\load($dir, $dtype);
$tok = Skein\tokenizers\load($dir);
$backend = ['embedInGraph' => !$opts['embed-on-host']] + ((int)$opts['prefill'] > 0 ? ['prefillChunk' => (int)$opts['prefill']] : []) + ($opts['device'] ? ['device' => $opts['device']] : []);
$gen = new Skein\models\Generator($model, (int)$opts['maxlen'], $backend);
$ids = $tok->encode($prompt);
fprintf(STDERR, "loaded in %.1f s; prompt %d tokens\n", microtime(true) - $t0, count($ids));
$t1 = microtime(true);
$new = [];
$first = null;
foreach ($gen->generate($ids, (int)$opts['tokens'], ['temperature' => (float)$opts['temperature'], 'top_p' => (float)$opts['top-p'], 'top_k' => (int)$opts['top-k'], 'seed' => $opts['seed'] !== null ? (int)$opts['seed'] : null, 'stop' => [$tok->id('<|im_end|>') ?? -1]]) as $id) {
    $first ??= microtime(true);
    $new[] = $id;
}
$t2 = microtime(true);
echo $opts['ids'] ? json_encode($new) : $prompt . $tok->decode($new), "\n";
fprintf(STDERR, "first token after %.2f s (prompt included), then %.1f tokens/s\n", $first - $t1, count($new) > 1 ? (count($new) - 1) / ($t2 - $first) : 0);
