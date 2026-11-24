--TEST--
ggml (round 96): where() over 65536 values and more (one kernel on ggml-cuda: select_own) with NaN, infinities and a one-value branch; topk()'s values over 248320 (gather_own); a max() whose operand has no NaN by construction (where(x == x, x, v): no NaN check) and one with NaN (NaN): as the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Equal, Full, Less, Max, Topk, Where};
$n = 248320;
mt_srand(3);
$v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax() * 8 - 4;
$v[5] = NAN; $v[77777] = INF; $v[123456] = -INF; $v[200000] = NAN;
$x = new Input('x', DType::Float32, [1, $n]);
$y = new Input('y', DType::Float32, [1, $n]);
$clean = new Where(new Equal($x, $x), $x, new Full([1, 1], -1e30, DType::Float32));
$g = new Graph([
    'w' => new Where(new Less($x, 0.0), $x, $y),                          // two full branches (NaN in x: the condition false)
    'w1' => new Where(new Less($x, 1.0), 2.5, $x),                       // a one-value branch
    'clean' => $clean,
    'vals' => (new Topk($clean, $n, -1))->values,                         // every value, sorted (gather_own)
    'mclean' => new Max($clean, -1, true),                                // no NaN by construction
    'mnan' => new Max($x, -1, true),                                      // NaN
]);
$in = ['x' => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [1, $n]), 'y' => Buffer::fromString(pack('g*', ...array_reverse($v)))->view(DType::Float32, [1, $n])];
$want = array_map(fn($t) => $t->jsonSerialize(), (new Project(backend: 'reference'))->compute($g, $in));
$same = fn($a, $b) => json_encode($a, JSON_PARTIAL_OUTPUT_ON_ERROR) === json_encode($b, JSON_PARTIAL_OUTPUT_ON_ERROR) && serialize($a) === serialize($b);
$ok = [];
foreach (Skein\backends()['ggml'] as $d) {
    $got = array_map(fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize(), (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in));
    $bad = [];
    foreach (['w', 'w1', 'clean', 'vals', 'mclean', 'mnan'] as $k => $name) if (!$same($got[$k], $want[$k])) $bad[] = $name;
    $ok[] = $bad ? "$d: " . implode(', ', $bad) . ' differ' : null;
}
echo implode("\n", array_filter($ok)) ?: 'every device: as the reference', "\n";
?>
--EXPECT--
every device: as the reference
