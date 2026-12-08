--TEST--
placement (widen round 14): a loop decomposed into many small values (an LSTM and a GRU over 5 steps of 3 x 4, trained one SGD step at the Trainer's default 'medium') is estimated at least at what the backend holds on every ggml device: inside the decomposition each value alive takes its bytes rounded up to the device's alignment (128 on ggml-cuda). The decomposition's walk counted the bare bytes of a few hundred values of 24 to 96 bytes. The memory gate's RNN row held 1.053 times its estimate on ggml-cuda once 'medium' became the default; at 'high' the emulation's extra had hidden the difference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\nn\{GRU, Linear, LSTM};
use Skein\nn\functional\MseLoss;
use Skein\train\{Rng, SGD, Trainer};
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
$f = fn(array $s, float $k) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * $k), range(1, array_product($s)))))->view(DType::Float32, $s);
$batch = ['x' => $f([5, 3, 4], 0.37), 'y' => $f([3, 2], 0.11)];
foreach (Skein\backends()['ggml'] as $dev) {
    $x = new Input('x', DType::Float32, [5, 3, 4]); $y = new Input('y', DType::Float32, [3, 2]);
    $r = new Rng(seed: 4);
    $lstm = new LSTM(4, 6, $x, rng: $r, name: 'lstm');
    $gru = new GRU(6, 6, $lstm, rng: $r, name: 'gru');
    $fc = new Linear(6, 2, $gru->hidden, rng: $r, name: 'fc');
    $t = new Trainer(new Graph(['y' => $fc]), loss: fn($o, $b) => new MseLoss($o['y'], $b['y']), optimizer: new SGD(lr: 0.1), backend: 'auto', options: ['devices' => ["ggml:$dev"]]);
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
