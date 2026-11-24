<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* generate.php <model dir> <device> [tokens]: the install tests' end-to-end check (docs/install.md): skein/std from Composer, a model loaded and
 * greedy tokens generated on the device. Prints the versions, the devices, the text and the token ids */
require 'vendor/autoload.php';
[, $dir, $device] = $argv;
$n = (int)($argv[3] ?? 24);
echo 'skein ', phpversion('skein'), ', buffers ', phpversion('buffers'), ', PHP ', PHP_VERSION, "\n";
echo 'devices: ', implode(', ', Skein\backends()['ggml'] ?? ['(no ggml plugin)']), "\n";
$model = Skein\models\load($dir, Buffers\DType::Float16);
$tok = Skein\tokenizers\load($dir);
$gen = new Skein\models\Generator($model, 256, ['backend' => 'ggml', 'device' => $device]);
$ids = [];
$t = microtime(true);
foreach ($gen->generate($tok->encode("<|im_start|>user\nWhat is the capital of Norway? One sentence.<|im_end|>\n<|im_start|>assistant\n"), $n) as $id) $ids[] = $id;
printf("%s: %d tokens in %.2f s\n", $device, count($ids), microtime(true) - $t);
echo 'text: ', json_encode($tok->decode($ids)), "\n";
echo 'ids: ', implode(',', $ids), "\n";
