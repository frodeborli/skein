--TEST--
ggml (compiler 4): the graph the compute-dtypes pass and fusion make is kept per device: ggml-cuda and ggml-cpu declare other dtypes (Float16: the CPU computes concat and mul in Float32, CUDA not), and a bound typed or fused for one device was cached under the backend's name alone (a placement's under no name). One graph computed on one device and then the other, in both orders: each device's results, bit for bit, and its translation's own conversions, those of the same graph made anew and computed on that device alone
--SKIPIF--
<?php $d = Skein\backends()['ggml'] ?? []; if (!extension_loaded('skein') || !in_array('ggml-cuda:0', $d, true) || !in_array('ggml-cpu:0', $d, true)) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Concat, Exp, Graph, Input, MatMul, Silu, Tanh};
$mk = function (DType $dt) {
    $x = new Input('x', $dt, [64, 96]); $w = new Input('w', $dt, [96, 96]);
    $m = new MatMul($x, $w);
    $s = new Silu($m) * $m + new Tanh($m) * 0.5;
    return new Graph(['y' => new Concat([$s, new Exp($m * 0.1), $m], 1), 's' => $s]);
};
$run = function (Graph $g, array $in, string $dev) {
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $dev]);
    $r = array_map(fn($t) => vis_flat($t), $p->compute($g, $in));
    return [$r, json_encode($p->stats($g)['plans'][0]['backend_info']['lowering_conversions_by'] ?? null)];
};
foreach ([DType::BFloat16, DType::Float16] as $dt) {
    $in = ['x' => vis_rand([64, 96], 1.0, $dt), 'w' => vis_rand([96, 96], 0.1, $dt)];
    foreach ([['ggml-cuda:0', 'ggml-cpu:0'], ['ggml-cpu:0', 'ggml-cuda:0']] as $order) {
        $g = $mk($dt);
        foreach ($order as $dev) {
            [$got, $conv] = $run($g, $in, $dev);
            [$alone, $aconv] = $run($mk($dt), $in, $dev);
            if ($got !== $alone || $conv !== $aconv) echo "{$dt->name}, ", implode(' then ', $order), ", on $dev: ", $got === $alone ? 'the same values' : 'other values', ", conversions $conv against $aconv alone", vis_seed(), "\n";
        }
    }
}
echo "done\n";
--EXPECT--
done
