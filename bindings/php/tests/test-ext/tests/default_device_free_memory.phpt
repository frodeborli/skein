--TEST--
Round 97: among several GPUs the default project takes the one with the most free memory (the test backend's test-gpu:0, 1 GiB free, and test-gpu:1, 3 GiB: test-gpu:1), and explain() says why
--SKIPIF--
<?php if (!extension_loaded('skein_test') || !isset(Skein\backends()['test']) || isset(Skein\backends()['ggml']) || isset(Skein\backends()['pjrt'])) die('skip needs the skein_test backend as the only plugin'); ?>
--INI--
skein_test.gpus=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
foreach (explode("\n", Skein\Project::default()->explain()) as $l) if (str_contains($l, 'names no device')) echo trim($l), "\n";
?>
--EXPECT--
a graph that names no device runs on: test:test-gpu:1 (the GPU with the most free memory (3072 MiB) of 2; a graph or a project that names a backend or device runs there, the reference backend too)
