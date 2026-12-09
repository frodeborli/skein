--TEST--
placement (widen round 15): a backend's own tensors (the small constants a ggml plan makes of its own, outside the graph's memory) are counted in the estimate where the walk of the values sets it, not only in the allocator's figure: an MLP's training step (8 -> 16 -> 4, ReLU, MSE, one SGD step, 16 rows), as the memory gate's MLP family row, holds at most its estimate on every ggml device but ggml-vulkan (estimate_folded_vulkan.phpt: open). With the parameter folding of the program its graph's memory came to the walk's figure exactly, and the plan's three 4-byte constants (384 bytes aligned on ggml-cuda) made it hold 1.04 times the estimate
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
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
foreach (array_diff(Skein\backends()['ggml'], ['ggml-vulkan:0']) as $dev) {   /* (ggml-vulkan: estimate_folded_vulkan.phpt) */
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
