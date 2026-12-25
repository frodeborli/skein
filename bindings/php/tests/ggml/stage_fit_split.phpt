--TEST--
placement (widen round 13): a stage of part of the program is estimated at least what its backend's allocator lays the stage's own program out in. Round 12 took ggml's allocator's figure (step_workspace()'s graph_bytes) only for a stage holding the whole program; in a plan of two stages (ggml-cuda capped, ggml-cpu) the CPU stage that gathers and dequantises Float16 experts (gallocr lays it out in 160 MB where the walk of its values peaks at 128: its free blocks fragment) held more than its estimate. Now the fit check asks the backend for each chosen stage's program, raises that block's need by the difference and plans again: held <= estimate on every stage
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
$d = Skein\backends()['ggml'];
if (!in_array('ggml-cpu:0', $d, true) || !in_array('ggml-cuda:0', $d, true)) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Take, Cast, Permute, MatMul, Tanh};

[$E, $O, $I, $n] = [16, 256, 128, 512];
$w = Buffer::fromString(str_repeat("\0", $E * $O * $I * 2))->view(DType::Float16, [$E, $O, $I]);
$ids = new Input('ids', DType::Int32, [1, $n]) + 0;
$g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
$graph = new Graph(['y' => new Tanh(new MatMul(new Input('x', DType::Float32, [1, $n, 1, $I]), $g))]);
$in = ['x' => Buffer::fromString(str_repeat("\0", $n * $I * 4))->view(DType::Float32, [1, $n, 1, $I]),
       'ids' => Buffer::fromString(pack('l*', ...array_map(fn($i) => ($i * 5 + 1) % $E, range(0, $n - 1))))->view(DType::Int32, [1, $n])];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => '1G', 'ggml:ggml-cpu:0'], 'placement' => 'pipeline',
    'pins' => ['take' => 'ggml:ggml-cpu:0', 'cast' => 'ggml:ggml-cpu:0', 'matmul' => 'ggml:ggml-cpu:0', 'tanh' => 'ggml:ggml-cuda:0']]);   /* (cleanup 8b: the
    * gather pinned with its product. ggml-cpu multiplies a mixture's Float16 experts by a Float32 activation as a gather and a product, not one
    * ggml_mul_mat_id (mul_mat_id_of()); the plugin's units() said "one unit" all the same until 8b, which kept the gather with the product. Told
    * the truth, the placement gathered on ggml-cuda (cheaper there) and sent the 100 MB copy to ggml-cpu: 3 stages, every one within its estimate) */
$p->compute($graph, $in);
$pl = $p->placement($graph, $in);
echo count($pl['stages']), " stages\n";
foreach ($pl['stages'] as $k => $s) {
    $held = $pl['ran'][$k]['backend_bytes'];
    if (getenv('SHOW')) printf("stage %d on %s: held %.1f MB, estimated %.1f MB (weights %.1f, state %.1f, activations %.1f)\n", $k, $s['device'] ?? '?', $held / 1e6, ($s['weights'] + $s['state'] + $s['activations']) / 1e6, $s['weights'] / 1e6, $s['state'] / 1e6, $s['activations'] / 1e6);
    echo "stage $k: held <= estimate: ", var_export($held + $s['state'] <= $s['weights'] + $s['state'] + $s['activations'], true), "\n";
}
?>
--EXPECT--
2 stages
stage 0: held <= estimate: true
stage 1: held <= estimate: true
