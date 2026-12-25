--TEST--
placement (cleanup 7): a device whose backend lays the values of its stages out in one buffer they use in turn (the ggml plugin: plan_memory_shared) holds the largest of its stages' activations, not their sum. A chain split by a pin (its middle operation on the host) has two stages on the card; under a cap that holds the card's weights and one stage's activations both stay there (before, the second went to the host: the activations counted twice). A device whose backend does not share (the reference backend) still counts the sum. Simulated devices: no GPU needed
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Tanh, Exp};

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
$h = new Input('x', DType::Float32, ['n', 1024]);
for ($i = 0; $i < 3; $i++) $h = new Tanh(new MatMul($h, zeros([1024, 1024])));   // 3 layers of 4 MB, 16 MB a value at n = 4096
$h = new Exp($h);                                                                   // pinned to the host
for ($i = 0; $i < 3; $i++) $h = new Tanh(new MatMul($h, zeros([1024, 1024])));
$g = (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 4096]]);
$card = ['kind' => 'cuda', 'memory' => '24G', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]];
$host = ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 40, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]];
function plan(Graph $g, array $sim, int $mb): string
{
    $p = (new Skein\Project(backend: 'auto', options: ['devices' => ['card' => "{$mb}M", 'host'], 'simulate' => $sim, 'pins' => ['exp' => 'host']]))->placement($g);
    return implode(' > ', array_map(fn($s) => "{$s['device']}({$s['operations']})", $p['stages']));
}
$whole = (new Skein\Project(backend: 'auto', options: ['devices' => ['card', 'host'], 'simulate' => ['card' => $card + ['backend' => 'ggml'], 'host' => $host], 'pins' => ['exp' => 'host']]))->placement($g)['stages'];
$w = $whole[0]['weights'] + $whole[2]['weights'];
$a = max($whole[0]['activations'], $whole[2]['activations']);
$mb = (int)ceil(($w + $a + $whole[0]['state'] + $whole[2]['state']) / 2**20) + 16;   // the weights, one stage's activations and the values handed over
echo 'one stage\'s activations under the cap, two over it: ', $mb * 2**20 < $w + $whole[0]['activations'] + $whole[2]['activations'] ? 'yes' : 'NO', "\n";
foreach (['ggml', 'reference'] as $be) echo "$be: ", plan($g, ['card' => $card + ['backend' => $be], 'host' => $host], $mb), "\n";
?>
--EXPECT--
one stage's activations under the cap, two over it: yes
ggml: card(5) > host(2) > card(6)
reference: card(5) > host(8)
