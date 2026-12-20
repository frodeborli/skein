<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The cost of a new prompt length (docs/design/performance.md, "Compile time is gated like memory"):
 *   php plan_cost.php <model> [limit ms] [lengths, e.g. 33,47,61,75,89,103]
 * A Generator with default options on one ggml device (SKEIN_DEVICE, default ggml-cuda:0; SKEIN_DEVICES='ggml:ggml-cuda:0,ggml:ggml-vulkan:0': placed
 * over those targets, each stage compiled for its own device). After a warm-up at another length, each length is fed twice (reset between): the
 * first token's time with the plan new, and with the plan reused; their difference is what the new length cost (placement, fusion, claims, the
 * backend's compile, the kernels' load). Prints each and the median; exit status 1 when the median is above the limit (0 or none: no limit).
 * <model>: a model directory or a GGUF file. SKEIN_TIMING=1 shows libskein's and the plugin's parts on stderr.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
[$file, $limit, $lengths] = [$argv[1], (float)($argv[2] ?? 0), array_map('intval', explode(',', $argv[3] ?? '33,47,61,75,89,103'))];
$opts = ['backend' => 'ggml', 'device' => getenv('SKEIN_DEVICE') ?: 'ggml-cuda:0'];
if ($ds = getenv('SKEIN_DEVICES')) $opts = ['backend' => 'auto', 'devices' => explode(',', $ds), 'measure' => false];
$gen = new Skein\models\Generator(Skein\models\load($file), max($lengths) + 64, $opts);
$first = function (int $n) use ($gen): float {
    $gen->reset();
    $t0 = microtime(true);
    foreach ($gen->generate(array_map(fn($i) => 1000 + $i * 7, range(1, $n)), 2) as $t) return (microtime(true) - $t0) * 1000;
    return NAN;
};
$first(16); $first(16);   // (the model's weights on the device, the decode plan, the kernels compiled)
$costs = [];
foreach ($lengths as $n) {
    $new = $first($n); $again = $first($n);
    $costs[] = $new - $again;
    printf("length %d: first token %.1f ms with a new plan, %.1f ms with it reused: the plan cost %.1f ms\n", $n, $new, $again, $new - $again);
}
sort($costs);
$median = $costs[intdiv(count($costs), 2)];
printf("plan cost of a new prompt length: median %.1f ms, worst %.1f ms%s\n", $median, end($costs), $limit > 0 ? sprintf(' (limit %.0f ms: %s)', $limit, $median <= $limit ? 'kept' : 'EXCEEDED') : '');
exit($limit > 0 && $median > $limit ? 1 : 0);
