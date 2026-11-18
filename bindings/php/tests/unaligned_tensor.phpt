--TEST--
A tensor viewed at a misaligned byte offset is refused with a clear error; its aligned copy works
--EXTENSIONS--
skein
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
$buf = new Buffer(4 * 4 + 1);
$t = $buf->view(DType::Float32, [4], offset: 1);
for ($i = 0; $i < 4; $i++) $t[$i] = $i + 1.5;
$x = new Skein\Input('x', DType::Float32, [4]);
try {
    ($x * 2.0)->compute(['x' => $t]);
} catch (ValueError $e) {
    echo $e->getMessage(), "\n";
}
$r = ($x * 2.0)->compute(['x' => $t->convert($t->dtype)]);
echo json_encode($r->toArray()), "\n";
try {
    Skein\quantize_blocks($t, 'q8_0');
} catch (ValueError $e) {
    echo $e->getMessage(), "\n";
}
?>
--EXPECT--
Skein needs tensors aligned to their element size (4 bytes); this view starts at a misaligned address: pass $tensor->convert($tensor->dtype), an aligned copy
[3,5,7,9]
Skein\quantize_blocks(): Argument #1 ($x) must be aligned to 4 bytes (a view at an odd byte offset: pass $t->convert($t->dtype), an aligned copy)
