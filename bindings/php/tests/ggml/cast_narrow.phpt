--TEST--
ggml: a captured tensor cast to a dtype ggml holds otherwise is converted on the host through that dtype (Int8 to UInt2 to Int8 and Int16 to Int4 to Int16 wrapped modulo 256, Complex64 to Bool read only the real part, Float64 to Int8 did not wrap); an Int32 input cast to Int8 in the graph wraps; every ggml device equals the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, Project};
$x32 = new Input('a', DType::Int32, [4]);
$g = new Graph([
    new Cast($x32, DType::Int8),   // (in the graph: wrapped to 8 bits)
    new Cast(new Cast(T(DType::Int8, [4], [1, 2, 3, 4]), DType::UInt2), DType::Int8),   // (captured tensors: converted on the host through the cast's dtype)
    new Cast(new Cast(T(DType::Int16, [3], [9, -1, 100]), DType::Int4), DType::Int16),
    new Cast(T(DType::Complex64, [3], [[0.0, 0.0], [0.0, 1.0], [2.0, 0.0]]), DType::Bool),
    new Cast(T(DType::Float64, [3], [300.0, -129.0, 127.0]), DType::Int8),
]);
$in = ['a' => T(DType::Int32, [4], [300, -129, 127, 256])];
$want = implode(' ', array_map('S', (new Project(backend: 'reference'))->compute($g, $in)));
echo "reference: $want\n";
foreach (Skein\backends()['ggml'] as $name) {
    $got = implode(' ', array_map('S', (new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, $in)));
    echo $name, ': ', $got === $want ? 'the same' : $got, "\n";
}
?>
--EXPECTREGEX--
reference: Int8\[44,127,127,0\] Int8\[1,2,3,0\] Int16\[-7,-1,4\] Bool\[false,true,true\] Int8\[44,127,127\]
(ggml-[a-z]+:\d+: the same\n?)+
