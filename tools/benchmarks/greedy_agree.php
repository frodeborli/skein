<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Token agreement of greedy decoding under two settings (a kernel with a tolerance contract against the one it replaces):
 *   php greedy_agree.php gen <model dir | file.gguf> [new tokens, 256] [plan options json] > a.jsonl     the tokens of each prompt below
 *   php greedy_agree.php cmp a.jsonl b.jsonl [least agreement, 0.99]
 * cmp counts, per prompt, the positions up to and including the first difference (the positions decided on the same context) and prints
 * the agreement over all of them: 1 - differences / positions; exit status 1 below the least agreement.
 * gen needs SKEIN_STD and the ggml plugin as the other benchmarks (SKEIN_DEVICE, default ggml-cuda:0).
 */
const PROMPTS = [
    "The history of the Hanseatic League begins in the twelfth century, when merchants from Lübeck",
    "<?php\n// A function that returns the n-th Fibonacci number, iteratively, with a docblock\nfunction fib(int \$n): int\n{\n",
    "Det var en mørk og stormfull natt på Vestlandet. Fiskerne i den lille bygda hadde",
    "Theorem. Every bounded monotone sequence of real numbers converges.\n\nProof. Let",
    "{\"users\": [{\"id\": 1, \"name\": \"Ada\", \"roles\": [\"admin\"]}, {\"id\": 2, \"name\":",
    "Q: Why is the sky blue during the day but red at sunset?\nA:",
    "def quicksort(xs):\n    \"\"\"Sort a list with quicksort and return a new list.\"\"\"\n",
    "Recipe: classic French onion soup. Ingredients: six large yellow onions, butter,",
];
if (($argv[1] ?? '') === 'cmp') {
    $rd = fn($f) => array_map(fn($l) => json_decode($l, true, 8, JSON_THROW_ON_ERROR)['tokens'], array_values(array_filter(file($f, FILE_IGNORE_NEW_LINES), fn($l) => str_starts_with($l, '{'))));
    [$a, $b] = [$rd($argv[2]), $rd($argv[3])];
    $pos = $diff = 0; $firsts = [];
    foreach ($a as $k => $ta) {
        $tb = $b[$k]; $n = min(count($ta), count($tb)); $first = null;
        for ($j = 0; $j < $n; $j++) if ($ta[$j] !== $tb[$j]) { $first = $j; break; }
        $pos += $first === null ? $n : $first + 1; $diff += $first === null ? 0 : 1; $firsts[] = $first;
    }
    $agree = $pos ? 1 - $diff / $pos : 0;
    echo json_encode(['prompts' => count($a), 'positions' => $pos, 'differences' => $diff, 'agreement' => round($agree, 5), 'first_difference' => $firsts]), "\n";
    exit($agree >= (float)($argv[4] ?? 0.99) ? 0 : 1);
}
if (($argv[1] ?? '') !== 'gen' || !isset($argv[2])) { fwrite(STDERR, "usage: php greedy_agree.php gen <model> [new tokens] [plan options json] | cmp a.jsonl b.jsonl [least]\n"); exit(2); }
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../bindings/php/skein-std') . '/vendor/autoload.php';
$file = $argv[2]; $new = (int)($argv[3] ?? 256);
$gguf = str_ends_with(strtolower($file), '.gguf');
$model = Skein\models\load($file, $gguf ? Buffers\DType::Float32 : Buffers\DType::Float16);
$tok = $gguf ? $model->weights->tokenizer() : Skein\tokenizers\load($file);
$gen = new Skein\models\Generator($model, 64 + $new + 8, json_decode($argv[4] ?? '{}', true, 4, JSON_THROW_ON_ERROR) + ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cuda:0']);
foreach (PROMPTS as $k => $p) {
    $out = [];
    $gen->reset();
    foreach ($gen->generate(array_slice($tok->encode($p), 0, 64), $new) as $id) $out[] = $id;
    echo json_encode(['prompt' => $k, 'tokens' => $out]), "\n";
}
