--TEST--
iree placement: a program that does not fit throws Skein\DoesNotFitException (a ValueError) with the breakdown as data: per device what it needs, what it has, and the parts
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use function Skein\matmul;

$h = new Input('x', DType::Float32, ['n', 2048]);
for ($i = 0; $i < 6; $i++) $h = matmul($h, Buffer::fromString(str_repeat("\0", 2048 * 2048 * 4))->view(DType::Float32, [2048, 2048])) + 1.0;
$g = new Graph(['y' => $h]);
$sim = ['g1' => ['kind' => 'cuda', 'memory' => '1G'], 'g2' => ['kind' => 'vulkan', 'memory' => '1G']];
try {
    Skein\iree\placement($g, ['devices' => ['g1' => '64M', 'g2' => '16M'], 'simulate' => $sim, 'dimensions' => ['n' => [1, 1, 8]]]);
} catch (Skein\DoesNotFitException $e) {
    var_dump($e instanceof ValueError);
    $b = $e->breakdown;
    echo $b['weights'] / 2**20, " MB of weights, short by ", ($b['needed'] - $b['available']) > 0 ? 'more than 0' : 'nothing', "\n";
    foreach ($b['devices'] as $d) echo $d['device'], ": needs ", round($d['needed'] / 2**20), " MB, has ", round($d['available'] / 2**20), " MB (weights ", $d['weights'] / 2**20, " MB, activations ", $d['activations'] > 0 ? '> 0' : '0', ", workspace ", isset($d['workspace']) ? 'given' : 'missing', ")\n";
}
// the same at run time, from compute()
try {
    $g->withBackend('iree', ['devices' => ['cpu' => '64M'], 'dimensions' => ['n' => [1, 1, 8]]])->compute(['x' => Buffer::fromString(str_repeat("\0", 2048 * 4))->view(DType::Float32, [1, 2048])]);
} catch (Skein\DoesNotFitException $e) { echo get_class($e), ": ", count($e->breakdown['devices']), " device\n"; }
?>
--EXPECT--
bool(true)
96 MB of weights, short by more than 0
g1: needs 96 MB, has 64 MB (weights 96 MB, activations > 0, workspace given)
g2: needs 96 MB, has 16 MB (weights 96 MB, activations > 0, workspace given)
Skein\DoesNotFitException: 1 device
