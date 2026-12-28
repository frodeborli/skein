--TEST--
placement + ggml-cuda (perf2): a fused kernel formed while a placed graph's stage is compiled is measured then, for that plan. The stage is compiled
by the placement's run, which is live while it waits for its plan; it counted as other work beside the measurement, so every kernel of the plan was
kept unmeasured and queued for the compile thread, whose answer only a later plan reads (a Trainer's step on one GPU: all its kernels, for the whole
training). Also an operand of more than 16M elements: measured where the device has room (until then never: "an operand of more than 16M
elements", the kernel kept)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE=1
SKEIN_PROFILE=none
SKEIN_KERNEL_NOCACHE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Tanh};
$f32 = fn(array $sh) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37), range(1, array_product($sh)))))->view(DType::Float32, $sh);
$counts = function (Project $p) { preg_match('/(\d+) measured, (\d+) waiting/', $p->explain(), $m); return $m ? [(int)$m[1], (int)$m[2]] : [0, 0]; };
$before = 0;
foreach ([[256, 256], [64 * 1024, 512]] as [$rows, $cols]) {   /* (65K x 512: 32M elements an operand) */
    $x = new Input('x', DType::Float32, [$rows, $cols]);
    $b = new Input('b', DType::Float32, [$rows, $cols]);
    $g = new Graph(['y' => new Tanh($x * $b + $b)]);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
    $p->compute($g, ['x' => $f32([$rows, $cols]), 'b' => $f32([$rows, $cols])]);
    [$timed, $waiting] = $counts($p);   /* (the process's: the kernels timed so far, those waiting for the compile thread) */
    echo "$rows x $cols: ", $timed > $before && $waiting === 0 ? 'measured in the run' : 'measured ' . ($timed - $before) . ", waiting $waiting", "\n";
    $before = $timed;
}
?>
--EXPECT--
256 x 256: measured in the run
65536 x 512: measured in the run
