--TEST--
ggml-cuda (compiler 4): a copy of a view whose rows are contiguous (a permute of a model's heads, [D, heads, rows] of [D, rows, heads]) is
the plugin's, 16 bytes a load where rows and strides allow, one element otherwise; Float32 and BFloat16, values exact
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Cast, Graph, Input, Mul, Permute, Reshape};

$flat = function ($t) { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->toArray(); $f = []; array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; }); return $f; };
foreach ([[[12, 96, 64], [1, 0, 2], DType::Float32], [[12, 96, 64], [1, 0, 2], DType::BFloat16], [[2, 3, 40, 24], [0, 2, 1, 3], DType::BFloat16], [[5, 7, 9], [1, 0, 2], DType::Float32], [[6, 10, 12], [1, 0, 2], DType::BFloat16]] as [$s, $perm, $dt]) {
    $x = new Input('x', DType::Float32, $s);
    $c = new Mul(new Cast($x, $dt), 2.0);   /* (a computed value) */
    $ps = array_map(fn($k) => $s[$k], $perm);
    $y = new Reshape(new Permute($c, $perm), [array_product($ps) / end($ps), end($ps)]);
    $g = new Graph(['y' => new Cast($y, DType::Float32)]);
    $vals = ['x' => T(DType::Float32, $s, array_map(fn($i) => sin($i * 0.37), range(0, array_product($s) - 1)))];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $flat($p->compute($g, $vals)[0]); $want = $flat((new Skein\Project(backend: 'reference'))->compute($g, $vals)[0]);
    $js = str_replace('\\"', '"', json_encode($p->stats($g)));
    preg_match_all('/"view_copies_own":(\d+)/', $js, $mm); preg_match_all('/"view_copies":(\d+)/', $js, $vm);
    $bad = 0;
    foreach ($want as $i => $v) $bad += (int)($got[$i] !== $v);
    printf("%s %s permuted %s: copies of views %d, the plugin's %d; %s\n", $dt->name, json_encode($s), json_encode($perm), array_sum(array_map('intval', $vm[1])), array_sum(array_map('intval', $mm[1])), $bad ? "$bad DIFFERENT" : "the reference's");
}
?>
--EXPECT--
Float32 [12,96,64] permuted [1,0,2]: copies of views 1, the plugin's 1; the reference's
BFloat16 [12,96,64] permuted [1,0,2]: copies of views 1, the plugin's 1; the reference's
BFloat16 [2,3,40,24] permuted [0,2,1,3]: copies of views 1, the plugin's 1; the reference's
Float32 [5,7,9] permuted [1,0,2]: copies of views 1, the plugin's 1; the reference's
BFloat16 [6,10,12] permuted [1,0,2]: copies of views 1, the plugin's 1; the reference's
