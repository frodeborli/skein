--TEST--
placement (archs round 13): the monotone search also tries the devices in the other order. A fast card with a cap that holds the layers at the end of a chain but not those at its start, listed before the host: the plan that starts on the host (the host the small first layers, the card the big last ones) is taken when it is more than 10% cheaper; at under 10% the listed order is kept. (Before: a three-block plan card > host > card, or whatever the free search ended with)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul};

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
function chain(array $widths): Graph   // a layer of width w is two products, 1024 x w and w x 1024: 8192 * w bytes
{
    $h = new Input('x', DType::Float32, [1, 1024]);
    foreach ($widths as $w) $h = new MatMul(new MatMul($h, zeros([1024, $w])), zeros([$w, 1024]));
    return new Graph(['y' => $h]);
}
$sim = [
    'fast' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
function plan(Graph $g, array $sim): string
{
    $p = (new Skein\Project(backend: 'auto', options: ['devices' => ['fast' => '11M', 'host'], 'simulate' => $sim]))->placement($g);
    return implode(' > ', array_map(fn($s) => "{$s['device']}(" . ($s['op_counts']['matmul'] ?? 0) . ')', $p['stages']));
}
// the card holds 11 MB: in the listed order it takes the first big layer and the host the rest; with the host first the card takes the small layers at the end (more of the
// weights than the first big layer): the host reads less, by more than 10% (the estimate says 4.2 ms against 6.4)
echo plan(chain([768, 768, 256, 256, 256, 256, 256, 256]), $sim), "\n";
// the reversed order is 6.5% cheaper here (2.82 ms against 3.02): the listed order stays
echo plan(chain([400, 400, 300, 300, 300, 300, 300, 300]), $sim), "\n";
?>
--EXPECT--
host(7) > fast(9)
fast(7) > host(9)
