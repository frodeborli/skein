--TEST--
placement (widen round 15, open): ggml-vulkan's plan of a folded program holds more than its estimate. The same MLP step as estimate_own_tensors.phpt: with the program's parameter folding (SKEIN_NO_FOLD=1: within) ggml-vulkan's graph is laid out in 7200 bytes where the estimate's activations are 6976 (held 8912, estimated 8640: 1.031); on ggml-cuda the folded graph came to the estimate exactly. As estimate_own_tensors.phpt: a backend's own tensors (the small constants a ggml plan makes of its own, outside the graph's memory) are counted in the estimate where the walk of the values sets it, not only in the allocator's figure: an MLP's training step (8 -> 16 -> 4, ReLU, MSE, one SGD step, 16 rows), as the memory gate's MLP family row, holds at most its estimate on every ggml device. With the parameter folding of the program its graph's memory came to the walk's figure exactly, and the plan's three 4-byte constants (384 bytes aligned on ggml-cuda) made it hold 1.04 times the estimate
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-vulkan:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-vulkan:0'); ?>
--XFAIL--
ggml-vulkan's graph of the folded program is laid out larger than the check translation's figure and the walk (open, widen round 15)
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Relu};
use Skein\nn\Linear;
use Skein\nn\functional\MseLoss;
use Skein\train\{Rng, SGD, Trainer};
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
$f = fn(array $s, float $k) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * $k), range(1, array_product($s)))))->view(DType::Float32, $s);
$batch = ['x' => $f([16, 8], 0.37), 'y' => $f([16, 4], 0.11)];
foreach (['ggml-vulkan:0'] as $dev) {
    $x = new Input('x', DType::Float32, [16, 8]);
    $r = new Rng(seed: 4);
    $fc1 = new Linear(8, 16, $x, rng: $r, name: 'fc1');
    $fc2 = new Linear(16, 4, new Relu($fc1), rng: $r, name: 'fc2');
    $t = new Trainer(new Graph(['y' => $fc2]), loss: fn($o, $b) => new MseLoss($o['y'], $b['y']), optimizer: new SGD(lr: 0.1), backend: 'auto', options: ['devices' => ["ggml:$dev"]]);
    $t->step($batch);
    $p = $t->placement();
    $bad = [];
    foreach ($p['stages'] as $k => $s) {
        $est = $s['weights'] + $s['state'] + $s['activations'];
        $held = ($p['ran'][$k]['backend_bytes'] ?? 0) + $s['state'];
        if ($held > $est) $bad[] = sprintf('stage %d held %d bytes, estimated %d (%.3f)', $k, $held, $est, $held / $est);
    }
    echo "$dev: ", $bad ? implode(', ', $bad) : 'held within the estimate', "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: held within the estimate\n?)+
