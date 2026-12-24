--TEST--
Tensor::to() (compiler round 20, issue #24): a host tensor of one element repeated (a broadcast view) is made in the device's memory, written there a piece at a time: zeroed state for a device is never whole in host memory. It was refused ("a tensor with gaps"), so state was made as host Buffers and moved: 32 slots of a 27B's state were 26 GB of host memory while the model loaded
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=256M
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
$hwm = fn() => (int)preg_replace('/\D/', '', explode("\n", (string)strstr((string)@file_get_contents('/proc/self/status'), 'VmHWM'))[0]) >> 10;   // MB, the most the process held
$host = Buffers\CpuDevice::get();
foreach (Skein\backends()['ggml'] as $name) {
    $dev = new Skein\ggml\Device($name);
    $ok = true;
    foreach ([[DType::Float32, pack('g', 1.5), 1.5], [DType::Float16, pack('v', 0x3e00), 1.5], [DType::Int64, pack('q', -7), -7], [DType::Float32, pack('g', 0), 0.0]] as [$dt, $bytes, $want]) {
        $t = Buffer::fromString($bytes)->view($dt, [1, 1, 1])->broadcastTo([3, 1000, 7])->to($dev);   // (and more than one piece below)
        $h = $t->to($host);
        $ok = $ok && $t->shape->toArray() === [3, 1000, 7] && $h[0][0][0] == $want && $h[1][500][3] == $want && $h[2][999][6] == $want;
    }
    $row = Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [1, 2])->broadcastTo([4, 2]);   // (repeated rows, not one element: refused as before)
    try { $row->to($dev); $gaps = 'moved'; } catch (\Throwable $e) { $gaps = 'refused'; }
    $line = "$name: values " . ($ok ? 'right' : 'WRONG') . "; rows repeated: $gaps";
    if (!str_starts_with($name, 'ggml-cpu') && $hwm()) {   // a device with memory of its own: 512 MB of zeros, 16 MB at a time
        $before = $hwm();
        $z = (new Buffer(4))->view(DType::Float32, [1, 1])->broadcastTo([1 << 13, 1 << 14])->to($dev);
        $grew = $hwm() - $before;
        $h = $z->slice(0, 8191, 1)->to($host);
        $line .= '; 512 MB of zeros: ' . ($grew < 128 && $h[0][0] == 0.0 && $h[0][16383] == 0.0 ? 'made on the device' : "host memory grew by $grew MB");
    }
    echo preg_replace('/^ggml-(cuda|vulkan|metal)\d*:\d+/', 'gpu', $line), "\n";
}
?>
--EXPECTREGEX--
((ggml-cpu:0: values right; rows repeated: refused|gpu: values right; rows repeated: refused(; 512 MB of zeros: made on the device)?)\n?)+
