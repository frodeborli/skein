--TEST--
ggml: argmax as skein-std writes it over several long rows at once (a batched decode step's logits): the two passes per row, ties, a row of equal values, a largest in the last place
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, Cast, Equal, Max, Neg, Reshape, Where};

function am($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
foreach ([151936, 1000] as $n) {
    mt_srand(5);
    $rows = [];
    $v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax(); $v[701] = 2.0; $v[$n - 5] = 2.0; $v[3] = 1.9; $rows[] = [$v, 701];
    $rows[] = [array_fill(0, $n, -1.5), 0];
    $v = []; for ($k = 0; $k < $n; $k++) $v[] = -$k; $v[$n - 1] = 5.0; $rows[] = [$v, $n - 1];
    $v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax(); $v[$n >> 1] = 3.0; $rows[] = [$v, $n >> 1];
    $want = array_column($rows, 1);
    $x = Buffer::fromString(pack('g*', ...array_merge(...array_column($rows, 0))))->view(DType::Float32, [count($rows), $n]);
    $g = new Graph(['i' => am(new Input('x', DType::Float32, [count($rows), $n]), $n)]);
    $bad = [];
    foreach (Skein\backends()['ggml'] as $d) {
        $got = (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
        if ($got !== $want) $bad[] = "$d: " . json_encode($got);
    }
    echo "$n x 4: ", $bad ? implode(', ', $bad) . ' (want ' . json_encode($want) . ')' : 'every device ' . json_encode($want), "\n";
}
?>
--EXPECT--
151936 x 4: every device [701,0,151935,75968]
1000 x 4: every device [701,0,999,500]
