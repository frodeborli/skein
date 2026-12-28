--TEST--
ggml-cuda: gelu_grad writes its result in dy's memory where it is dy's last reader (ggml's allocator does not reuse a custom operation's operand): a GELU MLP's backward pass held the gradients of the activation and of the pre-activation, two Float32 values of [tokens, hidden], at once, the peak of a training step (the chess encoder: 132 MiB a 512 boards each). The step's memory a token, at most 2 d + 12 h bytes and 1 KB (BFloat16 values the backward pass reads, and Float32 gradients of [tokens, hidden] at the peak: 12 800 bytes here); before, 4 h more (gelu_grad's own result: 16 896). The gradients agree with the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Cast, Gelu, Graph, Input, MatMul, Mul, Project, Sum};
[$d, $h] = [256, 1024];
mt_srand(7);
$f = fn(array $s, float $sc) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$w = ['w1' => $f([$d, $h], 0.1), 'b1' => $f([$h], 0.1), 'w2' => $f([$h, $d], 0.05)];
$data = fn(int $N) => $w + ['x' => $f([intdiv($N, 64), 64, $d], 1.0), 'r' => $f([intdiv($N, 64), 64, $d], 1.0)];   // (N tokens: rows of 64, as a sequence model's)
$step = function (array $v, string $backend) {
    $in = [];
    foreach ($v as $k => $t) $in[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $y = new MatMul(new Gelu(new MatMul($in['x'], $in['w1']) + $in['b1']), $in['w2']);
    $g = new Graph(Skein\grad(new Sum(new Mul($y, $in['r'])), ['dw1' => $in['w1'], 'dw2' => $in['w2']]));
    $p = $backend === 'reference' ? new Project(backend: 'reference') : new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $r = array_values($p->compute($g, $v));
    return [$backend === 'reference' ? 0 : $p->stats($g)['plans'][0]['backend_info']['graph_bytes'], $r];
};
[$small] = $step($data(4096), 'ggml');
[$large] = $step($data(8192), 'ggml');
$per = ($large - $small) / 4096;   // (a token's: the weights and their gradients cancel)
$bound = 2 * $d + 12 * $h + 1024;
if (getenv('SHOW')) printf("%.0f bytes a token, the bound %d\n", $per, $bound);
echo $per <= $bound ? "no Float32 value of [tokens, hidden] for gelu_grad's result\n" : sprintf("%.0f bytes a token, more than %d\n", $per, $bound);
$v = $data(256);
[, $want] = $step($v, 'reference');
[, $got] = $step($v, 'ggml');
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
$bad = [];
foreach ([0, 1] as $k) {   // (dw1, dw2)
    $a = $host($want[$k]); $b = $host($got[$k]);
    $sc = max(array_map('abs', $a)); $dr = 0.0;
    foreach ($a as $e => $x) $dr = max($dr, abs($x - $b[$e]));
    if (getenv('SHOW')) printf("dw%d from the reference %.2g\n", $k + 1, $dr / $sc);
    if (!($dr <= 2e-2 * $sc)) $bad[] = sprintf('dw%d from the reference %.2g', $k + 1, $dr / $sc);
}
echo $bad ? implode(', ', $bad) . "\n" : "the gradients within the reference\n";
?>
--EXPECT--
no Float32 value of [tokens, hidden] for gelu_grad's result
the gradients within the reference
