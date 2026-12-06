--TEST--
ggml: (archs round 6) the placement folds a gather of weights out of its estimate only where the plugin runs it as an indexed product (its units): the same experts read by two activation rows an id (a form the plugin gathers and dequantises in full) are estimated with the gathered copy
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) die('skip no ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Take, Cast, Permute, MatMul};

[$E, $O, $I, $n] = [16, 256, 128, 512];   /* the gathered copy: 512 rows of 256 x 128 Float32 = 64 MB */
$gathered = $n * $O * $I * 4;
foreach (['one row an id' => 1, 'two rows an id' => 2] as $name => $r) {
    $w = Buffer::fromString(str_repeat("\0", $E * $O * $I * 2))->view(DType::Float16, [$E, $O, $I]);
    $ids = new Input('ids', DType::Int32, [1, $n]) + 0;
    $g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
    $graph = new Graph(['y' => new MatMul(new Cast(new Cast(new Input('x', DType::Float32, [1, $n, $r, $I]), 'q8_1'), DType::Float32), $g)]);
    $in = ['x' => Buffer::fromString(str_repeat("\0", $n * $r * $I * 4))->view(DType::Float32, [1, $n, $r, $I]),
           'ids' => Buffer::fromString(pack('l*', ...array_map(fn($i) => ($i * 5 + 1) % $E, range(0, $n - 1))))->view(DType::Int32, [1, $n])];
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $p->compute($graph, $in);
    $s = $p->placement($graph, $in)['stages'][0];
    echo "$name: ", $s['activations'] >= $gathered ? 'the gathered copy is counted' : 'the gathered copy is folded away', "\n";
}
?>
--EXPECT--
one row an id: the gathered copy is folded away
two rows an id: the gathered copy is counted
