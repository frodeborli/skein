<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Inference of a LoRA-trained model: the base weights with a trained adapter merged in (Lora::merged(), in the checkpoint's dtype), greedy decoding of
 * a prompt on a reference (SKEIN_INFER_REFERENCE: "pjrt", XLA's Float32 products at precision 'highest', the default; "reference", the reference backend,
 * minutes per token for a 1B model) and on ggml-vulkan (and other ggml devices); the tokens must be the same (a difference only at a near-tie of the
 * reference's logits, greedy_agrees()). The claim: one model definition, trained on XLA, run on ggml.
 * Run: php -d extension=... lora_infer.php <model dir> <out dir of lora_torch.py> <adapter .safetensors> [n tokens] [ggml device ...]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\DType;
use Skein\models\Generator;
use Skein\train\Lora;

[$_, $dir, $out, $adapter] = $argv;
$n = (int)($argv[4] ?? 48);
$devs = array_slice($argv, 5) ?: ['ggml-vulkan:0'];
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$base = Skein\models\load($dir);
$lora = new Lora($base->weights, explode(',', $cfg['targets']), $cfg['rank'], (float)$cfg['alpha']);
$lora->fromPeft($adapter);
$w = $base->weights->withTensors($lora->merged($lora->values));
$m = new Skein\models\Llama($w, Skein\models\internal\config($dir));
$tok = Skein\tokenizers\load($dir);
$prompt = $tok->encode("ROMEO:\n", true);
$run = function (array $opts) use ($m, $prompt, $n): array {
    $g = new Generator($m, count($prompt) + $n + 1, $opts);
    $toks = []; $gaps = []; $tops = [];
    $next = null;
    foreach ($prompt as $i => $t) $next = $g->step($t, $i === count($prompt) - 1);
    for ($k = 0; $k < $n; $k++) {
        $l = $g->logits();
        $l = $l->buffer->device->hostAccessible ? $l : $l->to(Buffers\CpuDevice::get());
        $v = $l->jsonSerialize()[0];
        arsort($v);
        $best = array_slice($v, 0, 2, true);
        $toks[] = $next = (int)array_key_first($best);
        $gaps[] = reset($best) - end($best);
        $tops[] = reset($best);
        $g->step($next, true);
    }
    return [$toks, $gaps, $tops];
};
$rb = getenv('SKEIN_INFER_REFERENCE') ?: 'pjrt';
[$ref, $gaps, $tops] = $run(['backend' => $rb]);
echo "$rb: ", json_encode($ref), ' ', json_encode($tok->decode($ref)), "\n";
foreach ($devs as $d) {
    [$got] = $run(['backend' => 'ggml', 'device' => $d]);
    $why = Skein\models\internal\greedy_agrees($got, $ref, $gaps, $tops, DType::Float32);
    printf("%s: %s%s\n", $d, $got === $ref ? "identical ($n tokens)" : ($why === null ? 'agrees (a near-tie)' : "differs: $why"), $got === $ref ? '' : ' ' . json_encode($tok->decode($got)));
}
