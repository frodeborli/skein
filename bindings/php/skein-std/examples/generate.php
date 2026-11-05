<?php
/**
 * Generates text with a model directory (config.json + safetensors + tokenizer.json): Llama-family and Qwen3.5 models, dense or 4-bit quantised.
 *
 *   php examples/generate.php <model-dir> "prompt" [--tokens=50] [--dtype=float32|float16|bfloat16] [--cuda] [--graph] [--maxlen=2048]
 *                             [--temperature=0.7 --top-p=0.9 --top-k=40 --seed=1] [--ids] [--embed-on-host] [--chat] [--prefill=16]
 *
 * --cuda runs on the GPU (onnxruntime CUDA build; with float16 weights), --graph replays the captured step (CUDA graphs), --embed-on-host keeps the embedding table out of GPU memory.
 * Needs ext-buffers, ext-buffers-graph and, for speed, ext-buffers-onnx.
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\DType;

$opts = ['tokens' => 50, 'dtype' => 'float32', 'maxlen' => 2048, 'cuda' => false, 'graph' => false, 'ids' => false, 'embed-on-host' => false, 'chat' => false, 'temperature' => 0, 'top-p' => 1.0, 'top-k' => 0, 'seed' => null, 'prefill' => 0];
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
$backend = ['embedInGraph' => !$opts['embed-on-host'], 'prefillChunk' => (int)$opts['prefill']];
if ($opts['cuda']) {
    $backend += ['providers' => ['cuda', 'cpu'], 'cuda_graph' => (bool)$opts['graph']];
}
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
