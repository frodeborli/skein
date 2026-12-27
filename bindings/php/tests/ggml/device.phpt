--TEST--
ggml: Skein\ggml\Device moves tensors (Int64 too, held as Int32 on the device) to and from its memory; argmax gives the first index of the largest (ties included) as the reference backend does; a graph with an operation it cannot run fails naming the step
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, BitwiseLeftShift, Cast, Equal, Max, Neg, Reshape, Where};
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    $i = Buffer::fromString(pack('q*', 5, -7, 248319))->view(DType::Int64, [3]);
    $back = $i->to($d)->to(CpuDevice::get());
    $i8 = Buffer::fromString(pack('c*', -128, 5, 127))->view(DType::Int8, [3]);
    echo "$name Int8: ", json_encode(array_values(unpack('c*', $i8->to($d)->to(CpuDevice::get())->buffer->toString()))), "\n";
    $f = Buffer::fromString(pack('g*', 1.5, -2.25))->view(DType::Float32, [1, 2]);
    printf("%s: %s %s %s\n", $name, $i->to($d)->buffer->device->name === $name ? 'on the device' : 'elsewhere', json_encode(array_values(unpack('q*', $back->buffer->toString()))),
        json_encode(array_values(unpack('g*', $f->to($d)->to(CpuDevice::get())->buffer->toString()))));
    $x = new Input('x', DType::Float32, [1, 10]);
    /* skein-std's argmax(): the first index of the largest */
    $hit = new Equal($x, new Max($x, 1, true));
    $g = new Graph(['o' => new Cast(new Neg(new Max(new Neg(new Where($hit, new Reshape(new Arange(0, 10, 1, DType::Int32), [1, 10]), 10)), 1)), DType::Int64)]);
    foreach ([[1, 5, 2, 5, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [-1, -3, -1, -9, -2, -1, -5, -6, -7, -8], [0, 0, 0, 0, 0, 0, 0, 0, 0, 7]] as $v) {
        $t = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [1, 10]);
        $want = (new Project(backend: 'reference'))->compute($g, ['x' => $t])[0];
        $got = (new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, ['x' => $t])[0]->to(CpuDevice::get());
        printf("  argmax %s: %d %s\n", json_encode($v), unpack('q', $got->buffer->toString())[1], $got->buffer->toString() === $want->buffer->toString() ? 'as the reference' : 'DIFFERS');
    }
    try {
        (new Project(backend: 'ggml', options: ['device' => $name]))->compute((new Graph(['o' => new Cast(new BitwiseLeftShift(new Cast($x, DType::Int32), 1), DType::Float32)])), ['x' => Buffer::fromString(str_repeat("\0", 40))->view(DType::Float32, [1, 10])]);
        echo "  no error\n";
    } catch (Throwable $e) { echo '  ', get_class($e), $e->getCode() === Skein\E_UNSUPPORTED ? ' (E_UNSUPPORTED)' : ' (code ' . $e->getCode() . ')', ': ', preg_replace('/^.*step/', 'step', $e->getMessage()), "\n"; }
}
?>
--EXPECTF--
%AInt8: [-128,5,127]
%A: on the device [5,-7,248319] [1.5,-2.25]
  argmax [1,5,2,5,0,0,0,0,0,0]: 1 as the reference
  argmax [0,0,0,0,0,0,0,0,0,0]: 0 as the reference
  argmax [-1,-3,-1,-9,-2,-1,-5,-6,-7,-8]: 0 as the reference
  argmax [0,0,0,0,0,0,0,0,0,7]: 9 as the reference
  Error (E_UNSUPPORTED): step %d (bitwise_left_shift): bitwise_left_shift is not translated. To run it anyway%s
%A
