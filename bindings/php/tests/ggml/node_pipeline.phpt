--TEST--
ggml: (round 104) a skein-node on localhost as stage 2 of a pipeline (stage 1 the CPU here, stage 2 the node's GPU, or its CPU without one): a Qwen3.5 Generator with slot pools generates the tokens of one device. Its weights reach the node as file identities (path, size, sampled hash) and the node maps its own copy: with SKEIN_NODE_MAX_INLINE=4096 no captured tensor over 4 KB may go as bytes. A program with a lookup table lost the files of its captured tensors (the lookup front's program was built before they were set), and every weight went over the link
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use function Skein\models\load;

$secret = node_secret();
$data = realpath((getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std') . '/tests/data');
// (ternary round 3) the cache directory too: a Qwen3.5 checkpoint's value heads load reordered to the tiled order (Qwen3_5::tiled()), and
// the reordered tensors are files of skein-std's cache directory, which a node serves as it serves the checkpoint's
$cache = Skein\safetensors\Weights::cacheDir();
if (!is_dir($cache)) mkdir($cache, 0777, true);
[$proc, $addr, $log] = node_start($secret, ['--models', $data, '--models', $cache]);
node_client($addr, $secret, ['SKEIN_NODE_MAX_INLINE' => 4096]);
$nd = node_device('gpu') ?? node_device('cpu');
var_dump($nd !== null);
$dir = (getenv('SKEIN_STD') ?: __DIR__ . '/../../skein-std') . '/tests/data/qwen3_5-tiny';
$one = new Skein\models\Generator(load($dir, slots: 2), 64, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
$two = new Skein\models\Generator(load($dir, slots: 2), 64, ['backend' => 'auto', 'devices' => ['ggml:ggml-cpu:0', "node:$nd"], 'placement' => 'pipeline',
    'pins' => ['gated_delta_rule' => "node:$nd", 'attention_kv' => 'ggml:ggml-cpu:0']]);
$a = iterator_to_array($one->generate([5, 6, 7, 8], 6), false);
$b = iterator_to_array($two->generate([5, 6, 7, 8], 6), false);
var_dump($a === $b);
$devs = array_map(fn($s) => $s['device'] ?? '', $two->stats()['pipeline']['stages'] ?? []);
var_dump(in_array($nd, $devs, true), in_array('ggml-cpu:0', $devs, true));
$l = file_get_contents($log);
var_dump(str_contains($l, 'mapped ') && str_contains($l, 'model.safetensors'));
?>
--EXPECT--
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
