--TEST--
ggml-cuda (cleanup): a placement of one target asked with every input is planned at the inputs' sizes, as its runs are and as the one-device compile it stands for is: its stage is laid out by the backend, and the activations of the report before the first run are those the run then measures. Before, the report planned the program with its symbolic dimension at its bound (4096 rows for 300 given): the backend could not lay out a plan with an unknown dimension and the walk's estimate stood, 17.8 MB against 2.3 MB measured (Qwen4-35B-A3B's one-token sizing probe: 4.4 GB against 82 MB laid out, and "not one slot fits" on a 24 GB card)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Exp, Project};
$K = 512;
$W = Buffer::fromString(str_repeat(pack('v', 0x3400), $K * $K))->view(DType::Float16, [$K, $K]);
$g = (new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, ['n', $K])), $W)]))->withDimensions(['n' => 4096]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * 300))->view(DType::Float32, [300, $K])];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
$p->add($g);
$card = function () use ($p, $g, $in): array {
    foreach ($p->placement($g, $in)['stages'] as $s) if ($s['target'] === 'ggml:ggml-cuda:0') return [$s['activations'], $s['temporary_source']];
    return [-1, ''];
};
[$before] = $card();
$p->compute($g, $in);
[$after, $source] = $card();
echo "the run's figure is measured: ", $source === 'measured' ? 'yes' : "no ($source)", "\n";
echo "the report before the first run has the activations the run measures: ", $before === $after ? 'yes' : "no ($before against $after)", "\n";
?>
--EXPECT--
the run's figure is measured: yes
the report before the first run has the activations the run measures: yes
