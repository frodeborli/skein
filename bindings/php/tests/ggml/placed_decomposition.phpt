--TEST--
placement (archs round 8): a graph placed per shape whose stage needs a decomposition on its target (topk has no ggml kernel) runs it from the
program's expressions (reference:cpu capped at 1 KB in the first case: the ggml stage takes the products and the topk on any machine,
whatever the measured speeds); gpt-oss-120b over the 3090 and a skein-node failed with "stage 0 on ggml:ggml-cuda:0 needs decompositions, but its program
has no expressions" (the specialised program had no step expressions). A multi-device plan that does not fit throws Skein\DoesNotFitException
from placement() and from a run
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Topk};
$mk = fn($l) => Buffer::fromString(str_repeat(pack('g', 0.01 * ($l + 1)), 512 * 512))->view(DType::Float32, [512, 512]);   // 1 MB each
$in = new Input('x', DType::Float32, ['n', 512]);
$h = $in;
for ($l = 0; $l < 4; $l++) $h = new MatMul($h, $mk($l));
$g = (new Graph(['v' => (new Topk($h * (1.0 / 128), 2))->values]))->withDimensions(['n' => [1, 2, 4]]);
$x = Buffer::fromString(pack('g*', ...array_map(fn($i) => ($i % 7) * 0.25, range(0, 3 * 512 - 1))))->view(DType::Float32, [3, 512]);
[$want] = array_values((new Project(backend: 'reference'))->compute($g, ['x' => $x]));
$show = fn($y) => implode(' ', array_map(fn($r) => sprintf('%.2f', $r), [$y[0][0], $y[2][1]]));
echo "reference: ", $show($want), "\n";
foreach ([['ggml:ggml-cpu:0', 'reference:cpu' => '1K'], ['ggml:ggml-cpu:0' => '3M', 'reference:cpu' => '3M'], ['ggml:ggml-cpu:0' => '1500K', 'reference:cpu' => '1500K']] as $devs) {
    foreach (['placement', 'run'] as $how) {
        try {
            $p = new Project(backend: 'auto', options: ['devices' => $devs]);
            if ($how === 'placement') echo implode(' > ', array_map(fn($s) => "{$s['backend']}:{$s['device']}", $p->placement($g)['stages'])), ": ";
            else { [$y] = array_values(@$p->compute($g, ['x' => $x])); echo $show($y), "\n"; }
        } catch (Skein\DoesNotFitException $e) {
            echo "$how: does not fit (", count($e->breakdown['devices']), " devices)", $how === 'run' ? "\n" : '; ';
        }
    }
}
?>
--EXPECT--
reference: 96.45 96.57
ggml:ggml-cpu:0: 96.45 96.57
ggml:ggml-cpu:0 > reference:cpu: 96.45 96.57
placement: does not fit (2 devices); run: does not fit (2 devices)
