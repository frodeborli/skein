--TEST--
ggml-cuda: topk values and indices equal the reference; a plugin built without its CUDA kernels (-DSKEIN_GGML_CUDA_KERNELS=OFF) plans ggml's get_rows, not its own gather node it cannot compute ("the graph failed (-1)": Nemotron-H 30B on black, archs round 6)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project, Topk};
$flat = function ($t) { $o = []; array_walk_recursive($t, function ($v) use (&$o) { $o[] = (float)$v; }); return $o; };
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $name) {
    $bad = 0;
    foreach ([[1, 128, 6], [5, 128, 6], [3, 40, 4]] as [$R, $L, $k]) {
        $x = [];
        for ($i = 0; $i < $R * $L; $i++) $x[] = sin($i * 0.37 + $R) * 3.0;   // (distinct values)
        $buf = Buffers\Buffer::fromString(pack('f*', ...$x))->view(DType::Float32, [$R, $L]);
        $t = new Topk(new Input('x', DType::Float32, [$R, $L]), $k, -1);
        $g = new Graph(['v' => $t, 'i' => $t->indices]);
        $res = [];
        foreach ([['ggml', ['device' => $name]], ['reference', []]] as [$be, $opts]) {
            $res[$be] = array_map(fn($o) => $flat($o->jsonSerialize()), (new Project(backend: $be, options: $opts))->compute($g, ['x' => $buf]));
        }
        if ($res['ggml'] != $res['reference']) { $bad++; echo "R $R L $L k $k differ\n"; }
    }
    echo "$name: ", $bad ? "$bad wrong" : "equal", "\n";
}
?>
--EXPECTREGEX--
(ggml-cuda:\d+: equal\n?)+
