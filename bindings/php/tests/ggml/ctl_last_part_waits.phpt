--TEST--
ggml: a graph with a Callback runs in parts; when its last part has to wait for its turn on the device, the values it is bound to (the callback's
result) live until it has run. The callback runs another recipe of the project there, whose hold window keeps the device for 0.3 s: the last part's
lease waits, and its run comes back unfinished. Before, ctl_run() returned then and freed those values: the run read freed memory (4 MB, its own
mapping, unmapped when freed)
--SKIPIF--
<?php if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) echo 'skip needs ggml-cpu:0'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Mul, Full, Graph, Project};
$n = 1 << 20;
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0'], holdWindow: 0.3);
$a = new Graph(['y' => new Full([4], 1.0, DType::Float32) * 2.0]);
$p->add($a, name: 'a', rank: 'normal');
$x = new Input('x', DType::Float32, [$n]);
$b = new Graph(['y' => Expression::of($x, function (Tensor $t) use ($p, $a, $n): Tensor {
    $p->compute($a);
    return Buffer::fromString(str_repeat(pack('f', 5.0), $n))->view(DType::Float32, [$n]);
}, new Mul(null, 2.0))]);
$p->add($b, name: 'b', rank: 'normal');
$xv = Buffer::fromString(str_repeat(pack('f', 1.0), $n))->view(DType::Float32, [$n]);
for ($k = 0; $k < 3; $k++) {
    $t = microtime(true);
    $y = $p->compute($b, ['x' => $xv])[0];
    $waited = microtime(true) - $t >= 0.25;
    $v = array_unique(unpack('f*', ($y->buffer->device->hostAccessible ? $y : $y->to(Buffers\CpuDevice::get()))->buffer->toString()));
    echo "run $k: waited for its turn: ", $waited ? 'yes' : 'no', ", y ", json_encode(array_values($v)), "\n";
}
?>
--EXPECT--
run 0: waited for its turn: yes, y [10]
run 1: waited for its turn: yes, y [10]
run 2: waited for its turn: yes, y [10]
