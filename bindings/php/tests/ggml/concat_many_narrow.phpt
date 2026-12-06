--TEST--
ggml (widen round 9): a concatenation of many BFloat16 or Float16 parts is one padded value with the parts set into it (each part copied once),
as for Float32 parts; before, parts of another dtype than Float32 took the chain of two-part concats (each copying the parts before it again:
270 concat nodes in SmolLM2's BFloat16 step, its 30 layers' stacked gradients)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? []) || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Cast, Concat, Graph, Input, Project};
$parts = []; $v = [];
for ($j = 0; $j < 12; $j++) { $parts[] = new Input("p$j", DType::Float32, [1, 3, 8]); $v["p$j"] = Tensor::fromArray([array_map(fn($r) => array_map(fn($c) => sin($j * 31 + $r * 8 + $c), range(0, 7)), range(0, 2))], DType::Float32); }
foreach ([DType::BFloat16, DType::Float16] as $dt) {
    $g = new Graph(['y' => new Cast(new Concat(array_map(fn($p) => new Cast($p, $dt), $parts), 0), DType::Float32)]);
    $want = (new Project(backend: 'reference'))->compute($g, $v)[0]->toArray();
    $out = [];
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-cuda') && !str_starts_with($d, 'ggml-cpu')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $d]);
        $got = $p->compute($g, $v)[0];
        $got = ($got->buffer->device->hostAccessible ? $got : $got->to(Buffers\CpuDevice::get()))->toArray();
        $n = array_sum(array_map(fn($pl) => $pl['backend_info']['concat_nodes'] ?? -1, $p->stats($g)['plans']));
        $out[preg_replace('/:\d+$/', '', $d)] = sprintf('%s: %s, %d concat nodes', preg_replace('/:\d+$/', '', $d), $got === $want ? 'exact' : 'differs', $n);
    }
    ksort($out);
    echo $dt->name, ': ', implode('; ', $out), "\n";
}
?>
--EXPECT--
BFloat16: ggml-cpu: exact, 0 concat nodes; ggml-cuda: exact, 0 concat nodes
Float16: ggml-cpu: exact, 0 concat nodes; ggml-cuda: exact, 0 concat nodes
