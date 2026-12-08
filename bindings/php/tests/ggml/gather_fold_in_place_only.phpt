--TEST--
ggml: (archs round 6) the placement folds a gather of weights out of its estimate only where the plugin runs it as an indexed product (its units): the same experts read by two activation rows an id (a form the plugin gathers and dequantises in full) are estimated with the gathered copy. (widen round 12) The experts Q8_0, which ggml-cpu's integer products take as they are: Float16 experts it gathers and dequantises even one row an id (no integer product of Float16 weights there), which the estimate folded away (64 MB short of the 160 MB the plan held) until the plugin's step_workspace() measured its lowering; now counted; and ggml's allocator lays that graph out in 160 MB where the walk of its values peaks at 128 (its free blocks fragment): a stage of the whole program is estimated at least the allocator's own figure (step_workspace()'s graph_bytes, ggml_gallocr_reserve_n_size()), the estimate above what is held
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) die('skip no ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Quantized, Take, Cast, Permute, MatMul};

[$E, $O, $I, $n] = [16, 256, 128, 512];   /* the gathered copy: 512 rows of 256 x 128 Float32 = 64 MB */
$gathered = $n * $O * $I * 4;
$q8 = '';
for ($b = 0; $b < $E * $O * $I / 32; $b++) $q8 .= pack('v', 0x2400) . str_repeat("\1", 32);   /* Q8_0 blocks */
foreach (['one row an id' => [1, 'q8_0'], 'two rows an id' => [2, 'q8_0'], 'Float16 experts, one row an id' => [1, 'f16']] as $name => [$r, $kind]) {
    $w = $kind === 'f16' ? Buffer::fromString(str_repeat("\0", $E * $O * $I * 2))->view(DType::Float16, [$E, $O, $I])
        : new Quantized(Buffer::fromString($q8)->view(DType::UInt8, [strlen($q8)]), 'q8_0', [$E, $O, $I]);
    $ids = new Input('ids', DType::Int32, [1, $n]) + 0;
    $g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
    $graph = new Graph(['y' => new MatMul(new Cast(new Cast(new Input('x', DType::Float32, [1, $n, $r, $I]), 'q8_1'), DType::Float32), $g)]);
    $in = ['x' => Buffer::fromString(str_repeat("\0", $n * $r * $I * 4))->view(DType::Float32, [1, $n, $r, $I]),
           'ids' => Buffer::fromString(pack('l*', ...array_map(fn($i) => ($i * 5 + 1) % $E, range(0, $n - 1))))->view(DType::Int32, [1, $n])];
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $p->compute($graph, $in);
    $pl = $p->placement($graph, $in);
    $s = $pl['stages'][0];
    echo "$name: ", $s['activations'] >= $gathered ? 'the gathered copy is counted' : 'the gathered copy is folded away', '; the estimate above what is held: '
        . var_export($pl['ran'][0]['backend_bytes'] + $s['state'] <= $s['weights'] + $s['state'] + $s['activations'], true), "\n";
}
?>
--EXPECT--
one row an id: the gathered copy is folded away; the estimate above what is held: true
two rows an id: the gathered copy is counted; the estimate above what is held: true
Float16 experts, one row an id: the gathered copy is counted; the estimate above what is held: true
