--TEST--
MXFP4 (GGUF type 39, gpt-oss's experts): the reference's dequantisation (the definition: e2m1(q) * 2^(e - 127)) is ggml's to_float bit for bit but the sign of a zero (the OCP MX spec encodes the nibble 0x8 as -0, which the reference keeps; ggml's table gives +0; equal in every product and sum), for every nibble and for scales over the whole E8M0 range
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs the ggml plugin with its CPU device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Contiguous, Graph, Project, Quantized};

// 256 blocks: every scale byte once; the 16 data bytes cycle through all 256 values (both nibbles take every code)
$bytes = '';
for ($s = 0; $s < 256; $s++) {
    $blk = chr($s);
    for ($i = 0; $i < 16; $i++) $blk .= chr(($s * 7 + $i * 17) & 255);
    $bytes .= $blk;
}
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'mxfp4', [256, 32]);
$g = new Graph(['y' => new Contiguous(new Cast($w, DType::Float32))]);
$ref = (new Project(backend: 'reference'))->compute($g, [])[0];
$ggml = (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($g, [])[0];
$a = unpack('V*', $ref->buffer->toString()); $b = unpack('V*', $ggml->buffer->toString());
$bad = 0;
foreach ($a as $i => $x) {
    if ($x === $b[$i]) continue;
    $isnan = fn($u) => ($u & 0x7f800000) === 0x7f800000 && ($u & 0x7fffff);
    if ($isnan($x) && $isnan($b[$i])) continue;   // (NaN: any payload)
    if ((($x | $b[$i]) & 0x7fffffff) === 0) continue;   // (the nibble 8: the OCP MX spec's -0, kept by the reference; ggml's table gives +0)
    $bad++;
}
echo count($a), " values, ", $bad, " differ\n";
?>
--EXPECT--
8192 values, 0 differ
