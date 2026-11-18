--TEST--
placement on a simulated mixed rig (a 24G CUDA card, an 8G Vulkan card, the CPU): libskein's planner splits by the memory caps, keeps the device order, and a plan that does not fit throws Skein\DoesNotFitException with a per-device and per-stage breakdown
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Cast, MatMul, Take};

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
$h = new Input('x', DType::Float32, ['n', 1024]);
for ($i = 0; $i < 12; $i++) $h = new MatMul($h, zeros([1024, 1024])) + 1.0;   // 12 layers of 4 MB
$g = (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]);
$sim = [
    'cuda24' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'vk8' => ['kind' => 'vulkan', 'memory' => '8G', 'backend' => 'ggml', 'bw_gbps' => 400, 'link_gbps' => 12, 'matmul_gflops' => ['f32' => 8000, 'f16' => 8000, 'i8' => 8000]],
    'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
function plan(Graph $g, array $devices, array $sim, string $mode = 'auto'): string
{
    try {
        $p = (new Skein\Project(backend: 'auto', options: ['devices' => $devices, 'simulate' => $sim, 'placement' => $mode]))->placement($g);
    } catch (Skein\DoesNotFitException $e) { return 'does not fit'; }
    return implode(' > ', array_map(fn($s) => "{$s['backend']}:{$s['device']}(" . ($s['op_counts']['matmul'] ?? 0) . ')', $p['stages']));
}
echo plan($g, ['cuda24', 'vk8', 'host'], $sim), "\n";                                         // all on the big card
echo plan($g, ['cuda24' => '20M', 'vk8', 'host'], $sim), "\n";                                // it fits the Vulkan card: one stage there
echo plan($g, ['cuda24' => '20M', 'vk8' => '16M', 'host'], $sim), "\n";                       // three stages, the CPU last
echo plan($g, ['vk8' => '16M', 'cuda24' => '20M', 'host'], $sim, 'pipeline'), "\n";          // the order of the list is kept
echo plan($g, ['cuda24' => '20M', 'vk8' => '16M'], $sim), "\n";                               // 36 MB for 48 MB of weights
try {
    (new Skein\Project(backend: 'auto', options: ['devices' => ['cuda24' => '20M', 'vk8' => '16M'], 'simulate' => $sim]))->placement($g);
} catch (Skein\DoesNotFitException $e) {
    var_dump($e instanceof ValueError);
    $b = $e->breakdown;
    echo count($b['devices']), ' devices, ', count($b['stages']), " stages\n";
    foreach ($b['stages'] as $s) echo $s['target'], ': ', $s['operations'] > 0 ? 'ops' : 'none', ', weights ', round($s['weights'] / 2**20), ' MB, needs ', round($s['needed'] / 2**20), ' MB, has ', round($s['available'] / 2**20), ' MB, ', $s['fits'] ? 'fits' : 'does not fit', "\n";
}
// int4 weights are packed: 2048 x 1024 elements are 1 MB (they were counted as a byte each: the 27B AWQ model looked twice its size)
$w4 = Buffer::fromString(str_repeat("\0", 2048 * 1024 / 2))->view(DType::Int4, [2048, 1024]);
$i4 = new Input('i4', DType::Int64, [1]);
$p4 = (new Skein\Project(backend: 'auto', options: ['devices' => ['cuda24'], 'simulate' => $sim]))->placement((new Graph(['y' => new Cast(new Take($w4, $i4, 0), DType::Float32)])));
echo 'int4 weights: ', $p4['stages'][0]['weights'] / 1024, " KB\n";
// a cast of weights is folded when loading: it counts as weights in the new dtype, not as activations (the 27B's lm_head bf16 -> fp16 was 2.37 GB of activations)
$wb = Buffer::fromString(str_repeat("\0", 1024 * 1024 * 2))->view(DType::BFloat16, [1024, 1024]);
$xb = new Input('xb', DType::Float16, [1, 1024]);
$pb = (new Skein\Project(backend: 'auto', options: ['devices' => ['cuda24'], 'simulate' => $sim]))->placement((new Graph(['y' => new MatMul($xb, new Cast($wb, DType::Float16))])));
echo 'cast weights: ', $pb['stages'][0]['weights'] / 2**20, ' MB, activations under 1 MB: ', var_export($pb['stages'][0]['activations'] < 2**20, true), "\n";
// the faster device gets as many layers as it holds, the other the rest (the chain of the cheapest blocks put more there than it holds:
// the search moves only what does not fit)
foreach (['36M', '44M'] as $cap) echo "fast card capped at $cap: ", plan($g, ['cuda24' => $cap, 'vk8' => '40M'], $sim), "\n";
?>
--EXPECT--
ggml:cuda24(12)
ggml:vk8(12)
ggml:cuda24(4) > ggml:vk8(3) > ggml:host(5)
ggml:vk8(3) > ggml:cuda24(4) > ggml:host(5)
does not fit
bool(true)
2 devices, 2 stages
cuda24: ops, weights 16 MB, needs 16 MB, has 20 MB, fits
vk8: ops, weights 32 MB, needs 32 MB, has 16 MB, does not fit
int4 weights: 1024 KB
cast weights: 2 MB, activations under 1 MB: true
fast card capped at 36M: ggml:cuda24(8) > ggml:vk8(4)
fast card capped at 44M: ggml:cuda24(10) > ggml:vk8(2)
