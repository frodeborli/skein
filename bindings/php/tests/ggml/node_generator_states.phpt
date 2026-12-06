--TEST--
ggml: (archs round 6) a Generator on a skein-node's device keeps its states on the node: they are tensors of the node's device, not of the client's memory (Generator::deviceOf() knew only ggml and pjrt devices: the states stayed in the client's memory and went to the node and back at every step, 425 MB each way on Nemotron-H 30B: 0.1 tokens a second); and reset() zeroes them there
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif();
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php')) die('skip needs skein-std'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';

$secret = node_secret();
$std = realpath(__DIR__ . '/../../skein-std');
[$proc, $addr, $log] = node_start($secret, ['--models', "$std/tests/data/llama-tiny"]);
node_client($addr, $secret);
require "$std/vendor/autoload.php";
$m = Skein\models\load("$std/tests/data/llama-tiny");
$g = new Skein\models\Generator($m, 64, ['backend' => 'auto', 'devices' => ['node:n1/ggml-cpu:0']]);
$t = 1;
for ($i = 0; $i < 6; $i++) $t = $g->step($t);
$on = $total = 0;
foreach ((new ReflectionProperty($g, 'state'))->getValue($g) as $k => $s) { $total++; $on += $s->buffer->device->name !== 'cpu' && !$s->buffer->device->hostAccessible; }
echo "states on the node: $on of $total\n";
$g->reset();
$t = 1;
$a = []; for ($i = 0; $i < 3; $i++) $a[] = $t = $g->step($t);
$g->reset();
$t = 1;
$b = []; for ($i = 0; $i < 3; $i++) $b[] = $t = $g->step($t);
echo 'a reset sequence repeats: ', $a === $b ? 'yes' : 'no', "\n";
?>
--EXPECT--
states on the node: 4 of 4
a reset sequence repeats: yes
