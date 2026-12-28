--TEST--
ggml-cuda (compiler 4): the argmax of a Linear's output (a product at 'medium' and its bias) is the index of each row's largest score, as the host finds it in the same scores. Rows of more positions than Float32 holds exactly (2^24: argmax decomposed into max, equal, where) read the scores and their maximum, and the plugin took that reader for a backward pass's (a value read with something computed from it) and gave it the scores' BFloat16 copy: every index 0, the chess model's Argmax of its policy (SkeinApp, 3b46e7c9). Alone, beside the scores as an output (a second reader of the bias add, the product's epilogue), and at 'high'
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';   // (Argmax: skein-std's)
use Buffers\{Buffer, DType};
use Skein\{Argmax, Graph, Input, MatMul, Project, Transpose};
$f32 = fn(array $sh, float $z, float $s = 1.0) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $s * sin($i * 0.37 + $z), range(0, array_product($sh) - 1))))->view(DType::Float32, $sh);
[$rows, $D, $N] = [4096, 64, 4168];   // (rows x N = 17.1M, above 2^24)
$in = ['x' => $f32([$rows, $D], 0.1), 'w' => $f32([$N, $D], 0.7, 0.2), 'b' => $f32([$N], 0.3, 0.1)];
$x = new Input('x', DType::Float32, [$rows, $D]); $w = new Input('w', DType::Float32, [$N, $D]); $b = new Input('b', DType::Float32, [$N]);
$s = new MatMul($x, new Transpose($w, 0, 1)) + $b;
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
foreach (['medium', 'high'] as $prec) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: $prec);
    $bytes = $host($p->compute(new Graph(['s' => $s]), $in)[0]);
    $want = [];
    for ($r = 0; $r < $rows; $r++) { $v = unpack("g$N", $bytes, $r * $N * 4); $want[] = array_search(max($v), $v, true) - 1; }
    unset($bytes);
    foreach (['alone' => ['a' => new Argmax($s, -1)], 'beside the scores' => ['a' => new Argmax($s, -1), 's' => $s]] as $name => $outs) {
        $got = array_values(unpack('q*', $host($p->compute(new Graph($outs), $in)[0])));
        $ok = 0;
        foreach ($want as $r => $k) $ok += $got[$r] === $k;
        echo "$prec, $name: ", $ok === $rows ? "every row's index of its largest score" : "$ok of $rows rows (first " . implode(' ', array_slice($got, 0, 4)) . ', the host ' . implode(' ', array_slice($want, 0, 4)) . ')', "\n";
    }
}
?>
--EXPECT--
medium, alone: every row's index of its largest score
medium, beside the scores: every row's index of its largest score
high, alone: every row's index of its largest score
high, beside the scores: every row's index of its largest score
