--TEST--
ggml-cuda (compiler 4): an input of UInt8, Int8, UInt16, Int16 or Bool is uploaded as its bytes and widened on the device (VIS_WIDEN) to the dtype ggml holds (Int32; Bool Float32). Widened on the host it was 4 times the bytes over the bus and the host's conversion first (SkeinApp's chess boards: 2.0 ms of a step at 64 rows, 8.5 at 256). The values equal the reference backend's: the extremes of each dtype, a large input, a small one (the plan's shared buffer of small inputs), and an input that is already a device tensor (held widened: copied as it is on the device), and the same plan given each in turn
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Cast, Graph, Input, Where};
$kinds = [
    'UInt8' => [DType::UInt8, 'C', [0, 1, 127, 128, 255]],
    'Int8' => [DType::Int8, 'c', [-128, -1, 0, 1, 127]],
    'UInt16' => [DType::UInt16, 'v', [0, 1, 32767, 32768, 65535]],
    'Int16' => [DType::Int16, 's', [-32768, -1, 0, 1, 32767]],
    'Bool' => [DType::Bool, 'C', [0, 1, 1, 0, 1]],
];
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->buffer->toString();
$ref = new Skein\Project(backend: 'reference');
foreach ($kinds as $name => [$dt, $fmt, $edge]) {
    foreach (['large' => [64, 105], 'small' => [4, 5]] as $size => $shape) {
        $n = array_product($shape);
        $vals = array_map(fn($i) => $edge[$i % 5] , range(0, $n - 1));
        if ($n > 20) foreach ($vals as $i => &$v) if ($i % 7 == 3) $v = $dt === DType::Bool ? $i % 2 : $edge[($i * 3) % 5]; unset($v);
        $buf = Buffer::fromString(pack($fmt . '*', ...$vals))->view($dt, $shape);
        $x = new Input('x', $dt, $shape);
        $f = new Cast($x, DType::Float32);
        $g = new Graph(['f' => $dt === DType::Bool ? new Where($x, $f * 3.0, $f - 1.0) : $f * 0.5 + 1.0, 'i' => new Cast($x, DType::Int32)]);
        $want = array_map($host, $ref->compute($g, ['x' => $buf]));
        $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   // (one plan, its input from the host, the device, the host again)
        $dev = $buf->to(new Skein\ggml\Device('ggml-cuda:0'));
        foreach ([['host', $buf], ['device', $dev], ['host again', $buf]] as [$where, $in]) {
            $got = array_map($host, $p->compute($g, ['x' => $in]));
            $plan = $p->plan($g); $wid = 0;
            array_walk_recursive($plan, function ($v, $k) use (&$wid) { if ($k === 'widened_inputs') $wid += $v; });
            $ok = $got === $want;
            if (!$ok || $wid < 1) echo "$name $size from the $where: ", $ok ? 'the reference\'s values' : 'values differ from the reference', ", widened_inputs $wid\n";
        }
    }
}
echo "done\n";
?>
--EXPECT--
done
