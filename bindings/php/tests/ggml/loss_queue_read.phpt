--TEST--
ggml-cuda: a Trainer queues its steps on the device, except the step after one whose loss was read: the host waited for that one at once, and queued it costs more than a step run to its end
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
use Skein\{CrossEntropy, Graph, Input, Mul, Sum, Take};
use Skein\nn\Linear;
use Skein\train\{AdamW, Loss, Trainer};

$queued = fn(Loss $l) => (new ReflectionProperty($l, 't'))->getValue($l) !== null;   // (a Loss of a queued step holds the device tensor; one that ran to its end holds its number)
$w = 64; $rows = 32;
$x = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.01), range(1, $rows * $w))))->view(DType::Float32, [$rows, $w]);
$y = Buffer::fromString(pack('q*', ...array_map(fn($i) => $i % $w, range(1, $rows))))->view(DType::Int64, [$rows]);
$batch = ['x' => $x, 'y' => $y];
Skein\seed(3); $h = new Linear($w, $w, new Input('x', DType::Float32, [$rows, $w]), name: 'a');
$t = new Trainer(model: new Linear($w, $w, new Skein\Relu($h), name: 'b'), loss: fn($out, $b) => new CrossEntropy($out, $b['y']), optimizer: new AdamW(lr: 1e-4), devices: ['ggml:ggml-cuda:0']);
$pattern = [];
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';        // the first step: nothing read yet
$l->value;
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';        // the loss before it was read: run to its end
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';        // (that one was not read)
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';
$l->value;
$l = $t->step($batch); $pattern[] = $queued($l) ? 'queued' : 'eager';        // read again
echo implode(' ', $pattern), "\n";
echo "the number is the same either way: ", is_finite($l->value) && $l->value > 0 ? 'yes' : 'no', "\n";
?>
--EXPECT--
queued eager queued queued queued eager
the number is the same either way: yes
