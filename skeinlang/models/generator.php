<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The reference a recipe's tokens are compared with: skein-std's Generator, greedy, on the same model, prompt and target, under
 * prefer 'accuracy' (products at 'highest' precision, deterministic), in Float32 as the recipes compute.
 *
 *   php skeinlang/models/generator.php <model dir> <target: ggml-cuda:0, ggml-vulkan:0, pjrt ...> <id,id,...> <steps>
 *
 * Prints the new ids (comma-separated) on stdout, the time of the prefill and of each step on stderr.
 */
require __DIR__ . '/../../bindings/php/skein-std/vendor/autoload.php';

[, $dir, $target, $ids, $steps] = $argv + [null, null, null, null, null];
if ($steps === null) { fwrite(STDERR, "usage: generator.php <model dir> <target> <id,id,...> <steps>\n"); exit(2); }
$prompt = array_map('intval', explode(',', $ids));
$model = Skein\models\load($dir, Buffers\DType::Float32, project: new Skein\Project(prefer: 'accuracy', deterministic: true));
$opts = str_starts_with($target, 'ggml-') ? ['backend' => 'ggml', 'device' => $target] : ['backend' => $target];
$gen = new Skein\models\Generator($model, 256, $opts);
$out = [];
$t = hrtime(true);
foreach ($gen->generate($prompt, (int)$steps) as $id) {
    $now = hrtime(true);
    fprintf(STDERR, "step %d: %d (%.3f s)\n", count($out), $id, ($now - $t) / 1e9);
    $t = $now;
    $out[] = $id;
}
echo implode(',', $out), "\n";
