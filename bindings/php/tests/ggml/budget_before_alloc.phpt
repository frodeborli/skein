--TEST--
project budgets (tp round 1): a plan whose weights do not fit what the project's budget on its device still allows is refused before the
plugin allocates them. The budget was checked only when the run took its lease, after the compile had allocated the weights: on lw1 (GPUs
shared with a production service) a model pinned under a 6 GB budget asked ggml-cuda for 28.6 GB
--SKIPIF--
<?php if (!extension_loaded('skein') || !(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$K = 2048; $N = 4096;   // a Float32 weight of 33.6 MB
$W = Buffer::fromString(str_repeat(pack('f', 0.25), $K * $N))->view(DType::Float32, [$K, $N]);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $K]), $W)]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 1.0), $K))->view(DType::Float32, [1, $K])];
foreach (array_values(array_unique([Skein\backends()['ggml'][0], 'ggml-cpu:0'])) as $i => $dev) {   // (the first device, and ggml-cpu when that is another)
    if (!in_array($dev, Skein\backends()['ggml'], true)) continue;
    $kind = $i ? 'cpu' : 'first';
    try {
        (new Project("ggml:$dev=20M"))->compute($g, $in);
        echo "$kind, 20M: ran\n";
    } catch (Skein\DoesNotFitException $e) {
        echo "$kind, 20M: refused", str_contains($e->getMessage(), "the project's budget on $dev allows") ? ' before the weights were allocated' : ': ' . $e->getMessage(), "\n";
    }
    $p = new Project("ggml:$dev=200M");
    [$y] = $p->compute($g, $in);
    echo "$kind, 200M: ", $y->toArray()[0][0], "\n";
}
?>
--EXPECTF--
first, 20M: refused before the weights were allocated
first, 200M: 512
%A
