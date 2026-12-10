--TEST--
ggml-cuda, compiler round 2: a graph compiled again in one process gets the plan it got the first time (the first compile of a graph in a process picked an order of its nodes by measuring and, where that was the order as built, restored it from its node list: the empty views ggml-cuda's graph_optimize asked for after each gate/up/GLU were gone, and every later compile, taking the remembered pick, kept them: two nodes more a layer, another plan_info and fingerprint for the same graph; a deterministic Generator's replayed plan was not the recorded one)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
$std = getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std';
$dir = "$std/tests/data/llama-tiny";
$file = sys_get_temp_dir() . '/skein-plan-twice-' . getmypid() . '.gguf';
register_shutdown_function(fn() => @unlink($file));
Skein\gguf\export(new Skein\safetensors\Weights($dir), $dir, $file, 'q8_0');   /* (block-quantised weights: the gate and up products ggml-cuda fuses with their GLU) */
$seen = [];
for ($i = 0; $i < 4; $i++) {
    $p = new Skein\Project(deterministic: true);
    $g = new Skein\models\Generator(Skein\models\load($file, project: $p), 32, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
    iterator_to_array($g->generate([1, 5, 9, 2], 6), false);
    $rec = $p->plan($g->graph());
    $seen[] = [array_map(fn($e) => $e['info']['nodes'] ?? null, $rec['plans']), $rec['fingerprint']];
}
foreach ($seen as $i => $s) if ($s !== $seen[0]) echo "compile $i: ", json_encode($s), " is not compile 0: ", json_encode($seen[0]), "\n";
echo count($seen), " compiles, ", count(array_unique(array_map('json_encode', $seen))), " distinct plan(s)\n";
?>
--EXPECT--
4 compiles, 1 distinct plan(s)
