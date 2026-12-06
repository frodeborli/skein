--TEST--
ggml (widen round 6): a sum over axes that include the innermost ones and others (batch norm's sum over N, H and W per channel) sums the
innermost first as rows of the value where it lies, then the rest on that smaller result (it copied the whole value into the reduced axes'
order first: most of ResNet-50's element-by-element copies); the same values as the reference within Float32's rounding, on every ggml device
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input, Sum};
$shape = [3, 5, 7, 11];
$n = array_product($shape);
$x = new Input('x', DType::Float32, $shape);
$vals = ['x' => T(DType::Float32, $shape, array_map(fn($i) => (($i * 37) % 101 - 50) * 0.03125, range(0, $n - 1)))];
$cases = [[0, 2, 3], [1, 3], [0, 1, 3], [0, 3], [2, 3], [3]];
$outs = [];
foreach ($cases as $k => $axes) { $outs["s$k"] = new Sum($x, $axes); $outs["k$k"] = new Sum($x, $axes, keepdims: true); }
$g = new Graph($outs);
$flat = function ($t) { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray(); $f = []; array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; }); return $f; };
$want = array_map($flat, (new Skein\Project(backend: 'reference'))->compute($g, $vals));
$bad = [];
foreach (Skein\backends()['ggml'] ?? [] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $got = array_map($flat, (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $vals));
    foreach ($got as $k => $f) {
        $e = 0; foreach ($want[$k] as $i => $v) $e += (int)(abs($f[$i] - $v) > 1e-5 * max(1.0, abs($v)));
        if ($e || count($f) !== count($want[$k])) $bad[] = "$d output $k: $e differ";
    }
}
echo $bad ? implode("\n", $bad) : 'every sum as the reference', "\n";
?>
--EXPECT--
every sum as the reference
