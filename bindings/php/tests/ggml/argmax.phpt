--TEST--
ggml: argmax as skein-std writes it (the first index of the largest) over long rows, which the plugin finds in two passes (rows of a power of two, then the best of the bests): ties at both ends of a row of 128,256 and 151,936 values, a row of equal values, and a row whose largest is in the last place
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, Cast, Equal, Max, Neg, Reshape, Where};

function am($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
foreach ([128256, 151936] as $n) {
    mt_srand(3);
    $cases = [];
    $v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax(); $v[70001] = 2.0; $v[$n - 5] = 2.0; $v[3] = 1.9; $cases['ties'] = [$v, 70001];
    $cases['equal'] = [array_fill(0, $n, -1.5), 0];
    $v = []; for ($k = 0; $k < $n; $k++) $v[] = -$k; $v[$n - 1] = 5.0; $cases['last'] = [$v, $n - 1];
    $g = new Graph(['i' => am(new Input('x', DType::Float32, [1, $n]), $n)]);
    foreach ($cases as $name => [$vals, $want]) {
        $x = Buffer::fromString(pack('g*', ...$vals))->view(DType::Float32, [1, $n]);
        $bad = [];
        foreach (Skein\backends()['ggml'] as $d) {
            $got = (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize()[0];
            if ($got !== $want) $bad[] = "$d: $got";
        }
        echo "$n $name: ", $bad ? implode(', ', $bad) . " (want $want)" : "every device $want", "\n";
    }
}
?>
--EXPECT--
128256 ties: every device 70001
128256 equal: every device 0
128256 last: every device 128255
151936 ties: every device 70001
151936 equal: every device 0
151936 last: every device 151935
