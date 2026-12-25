--TEST--
ggml, compiler round 4: a Generator's prompts of many lengths run on one plan made at the bound of the step graph's tokens (its prefill chunk), with no plan compiled for a new length, and give the tokens of the reference backend (a plan per prompt length had been compiled before: claims, fusion and the plugin's translation for every new length). Llama and Qwen3.5's recurrent layers (a row past the prompt's would advance their states)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
$std = getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std';
$lens = [16, 5, 11, 3, 37, 9, 2, 16, 1];
$prompt = fn(int $n, int $k) => array_map(fn($i) => 3 + (($i + 7 * $k) * 31) % 120, range(0, $n - 1));
$tokens = function (Skein\models\Generator $g) use ($lens, $prompt) {
    $r = [];
    foreach ($lens as $k => $n) { $g->reset(); $r[] = iterator_to_array($g->generate($prompt($n, $k), 3), false); }
    return $r;
};
$plans = fn(Skein\models\Generator $g) => count($g->stats()['plans'] ?? []);
foreach (['llama-tiny', 'qwen3_5-tiny'] as $model) {
    $dir = "$std/tests/data/$model";
    $want = $tokens(new Skein\models\Generator(Skein\models\load($dir, project: new Skein\Project(backend: 'reference')), 64, ['backend' => 'reference', 'prefillChunk' => 16]));
    foreach (Skein\backends()['ggml'] as $dev) {
        if (str_starts_with($dev, 'ggml-rpc')) continue;
        $g = new Skein\models\Generator(Skein\models\load($dir, project: new Skein\Project()), 64, ['backend' => 'ggml', 'device' => $dev, 'prefillChunk' => 16]);
        $g->reset(); iterator_to_array($g->generate($prompt(16, 99), 3), false);   // (the plans of a prompt piece and a decode step)
        $before = $plans($g);
        $got = $tokens($g);
        $after = $plans($g);
        echo "$model $dev: ", $got === $want ? 'the reference\'s tokens' : 'tokens ' . json_encode($got) . ' not ' . json_encode($want), ', ', $after === $before ? 'no plan compiled for a new length' : ($after - $before) . " plans compiled for new lengths ($before before)", "\n";
    }
}
?>
--EXPECTREGEX--
(llama-tiny ggml-[a-z]+:\d+: the reference's tokens, no plan compiled for a new length\n)+(qwen3_5-tiny ggml-[a-z]+:\d+: the reference's tokens, no plan compiled for a new length\n?)+
