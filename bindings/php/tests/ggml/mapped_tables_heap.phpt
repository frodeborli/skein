--TEST--
ggml (round 96): a small table only looked up in (rotary cos/sin caches gathered by position ids, an ONNX model) in a fresh project 300 times on ggml-cuda: no abort. Mapping such a table registered the heap pages around it, and an input buffer starting in them and ending past them failed CUDA's upload ("invalid argument", about one run in six of onnx_ops.phpt); tables under SK_MAPPED_LOOKUP_MIN_BYTES keep the lookup front
--SKIPIF--
<?php if (!extension_loaded('skein') || !array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
$dir = __DIR__ . '/../onnx/models/ops';
$spec = json_decode(file_get_contents("$dir/rotary_interleaved.json"), true);
$mk = fn(array $s) => Buffer::fromString(pack($s['dtype'] === 'int64' ? 'q*' : 'f*', ...$s['data']))->view($s['dtype'] === 'int64' ? DType::Int64 : DType::Float32, $s['shape']);
$want = null; $same = true;
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $dev) {
    for ($r = 0; $r < 300; $r++) {
        $g = Skein\onnx\load("$dir/rotary_interleaved.onnx");
        $in = [];
        foreach ($spec['inputs'] as $k => $s) if (isset($g->inputs[$k])) $in[$k] = $mk($s);
        $o = (new Skein\Project(backend: 'ggml', options: ['device' => $dev]))->compute($g, $in);
        $v = reset($o)->to(Buffers\CpuDevice::get())->buffer->toString();
        if ($want === null) $want = $v; elseif ($v !== $want) $same = false;
    }
}
echo $same ? "300 projects on every ggml-cuda device: the same results\n" : "the results differ\n";
?>
--EXPECT--
300 projects on every ggml-cuda device: the same results
