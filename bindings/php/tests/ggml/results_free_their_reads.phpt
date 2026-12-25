--TEST--
ggml (compiler round 4): a plan at a bound (its values decide how many tokens a run holds) takes the order of least memory, least peak memory first among them (PyTorch Inductor's topological_sort_lpmf), on a backend that fuses too: 8 layers whose new state is computed from a row of a large value each (as a Gated DeltaNet layer's result holds its output and its new state), the states written after the layers and listed after the output, hold at most 4 of those values at a time, not all 8. Before, every order the plugin tried made the states at the graph's end, and on a backend that fuses no order but the one as built was measured: Qwen4-35B-A3B's 30 Gated DeltaNet results and convolution inputs, 2.4 MB a token, so its 64-token plan held 174 MiB of values. On ggml-cpu and ggml-cuda (ggml-vulkan orders the nodes itself), the states and the output as the reference's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Exp, Graph, Input, Project, Slice, Tanh};
$M = 2048; $D = 1024; $L = 8;   /* each layer's large value: 8 MiB */
$x = new Input('x', DType::Float32, ['n', $D]);   /* (its rows a named dimension up to M: a plan at a bound, as a prompt's step graph) */
$es = [];
$h = $x;
for ($l = 0; $l < $L; $l++) {
    $es[] = $e = new Exp($h * (0.5 + 0.01 * $l));
    $h = new Tanh($e);
}
$y = new Slice($h, [[0, 1], [null, null]]);
/* each layer's new state, computed from its first row (a value of its own, not a view), written after the layers and listed after the output: so
 * every order the plugin tries as it is built (the program's, the nodes' creation, from the output back) has them at the end, as Qwen4-35B-A3B's
 * step graph had its states' copies */
$out = ['y' => $y];
foreach ($es as $l => $e) $out["s$l"] = new Slice($e, [[0, 1], [null, null]]) * 2.0;
$g = (new Graph($out))->withDimensions(['n' => [1, $M, $M]]);
$vals = [];
for ($i = 0; $i < $M * $D; $i++) $vals[] = (($i * 37) % 101) / 101.0 - 0.5;
$in = ['x' => Buffer::fromString(pack('f*', ...$vals))->view(DType::Float32, [$M, $D])];
$want = array_map(fn($t) => $t->toArray(), (new Project(backend: 'reference'))->compute($g, $in));
$big = $M * $D * 4;
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'rpc') || str_starts_with($d, 'ggml-vulkan')) continue;   /* (ggml-vulkan's graph_optimize orders the nodes itself, after ours: 7 of 8 alive there) */
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $got = array_map(fn($t) => $t->to(Buffers\CpuDevice::get())->toArray(), $p->compute($g, $in));
    $same = true;
    foreach ($want as $k => $w) $same = $same && max(array_map(fn($a, $b) => abs($a - $b), array_merge(...$w), array_merge(...$got[$k]))) <= 1e-4;
    $vb = -1;   /* (the plan's values as its memory plan measured them: the largest of its plans') */
    foreach ($p->stats($g)['plans'] ?? [] as $pl) $vb = max($vb, (int)($pl['backend_info']['graph_bytes'] ?? -1));
    printf("%s: %s; %s\n", $d, $same ? 'as the reference' : 'not as the reference',
        $vb >= 0 && $vb <= 4 * $big ? 'at most 4 of the large values alive' : sprintf('%.1f of the large values alive', $vb / $big));
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: as the reference; at most 4 of the large values alive\n?)+
