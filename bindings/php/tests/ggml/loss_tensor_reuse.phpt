--TEST--
ggml-cuda: the device tensor of a Trainer's loss is written again by the next step once its Loss was read (a loop that reads every loss allocates none per step); a loss not read keeps its own
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=4G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{CrossEntropy, Input};
use Skein\nn\Linear;
use Skein\train\{AdamW, Loss, Trainer};

$w = 64; $rows = 32;
$batch = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.01), range(1, $rows * $w))))->view(DType::Float32, [$rows, $w]),
          'y' => Buffer::fromString(pack('q*', ...array_map(fn($i) => $i % $w, range(1, $rows))))->view(DType::Int64, [$rows])];
Skein\seed(3); $h = new Linear($w, $w, new Input('x', DType::Float32, [$rows, $w]), name: 'a');
$t = new Trainer(model: new Linear($w, $w, new Skein\Relu($h), name: 'b'), loss: fn($out, $b) => new CrossEntropy($out, $b['y']), optimizer: new AdamW(lr: 1e-4), devices: ['ggml:ggml-cuda:0']);
$tensor = fn(Loss $l) => (new ReflectionProperty($l, 't'))->getValue($l);
$ids = [];
for ($i = 0; $i < 4; $i++) { $l = $t->step($batch); $ids[] = spl_object_id($tensor($l)); $l->value; }   // read each
echo "read each: one tensor for the steps after the first: ", count(array_unique(array_slice($ids, 1))) === 1 ? 'yes' : 'NO', "\n";
$a = $t->step($batch); $b = $t->step($batch); $c = $t->step($batch);   // none read
$same = $tensor($a) === $tensor($b) || $tensor($b) === $tensor($c) || $tensor($a) === $tensor($c);
echo "not read: each step has its own: ", $same ? 'NO' : 'yes', "\n";
echo "the values are right: ", is_finite($c->value) && is_finite($a->value) && $a->value > 0 ? 'yes' : 'no', "\n";
?>
--EXPECT--
read each: one tensor for the steps after the first: yes
not read: each step has its own: yes
the values are right: yes
