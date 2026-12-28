--TEST--
ggml (compiler 4): fmod of floats as ggml lowers it (SKEIN_FUSE=0: not a generated kernel) equals the reference backend's (C's fmod) at every value: |a| < |b| is a itself, the dividend's sign, -0, infinities and NaN, by 3, -3, 0.5 and -0.5. It was the floored remainder corrected by b where a and b differ, which cancelled: fmod(-0.0199, 3) was 3 - 0.0199 - 3, wrong in its last 17 bits, and a zero remainder of a negative a was +0 (3638 of the 16384 values here)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_FUSE=0
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Fmod, Graph, Input};
$n = 4096; $vals = [];
for ($i = 0; $i < $n; $i++) $vals[] = match ($i % 16) { 0 => INF, 1 => -INF, 2 => NAN, 3 => 0.0, 4 => -0.0, 5 => (float)($i % 7 - 3), 6 => sin($i) * 0.05, default => sin($i * 0.37) * 50 };
$x = new Input('x', DType::Float32, [64, 64]);
$in = ['x' => Buffer::fromString(pack('g*', ...$vals))->view(DType::Float32, [64, 64])];
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->buffer->toString();
$targets = array_values(array_filter(Skein\backends()['ggml'], fn($d) => in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)));
$bad = 0;
foreach ([3.0, -3.0, 0.5, -0.5] as $d) {
    $g = new Graph(['y' => new Fmod($x, $d)]);
    $want = unpack('g*', $host((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]));
    foreach ($targets as $dev) {
        $got = unpack('g*', $host((new Skein\Project(backend: 'ggml', options: ['device' => $dev]))->compute($g, $in)[0]));
        $off = 0;
        foreach ($want as $i => $a) if (!(is_nan($a) ? is_nan($got[$i]) : pack('g', $a) === pack('g', $got[$i]))) { if ($off++ < 3) printf("fmod(%.9g, %g) on %s: %.9g, the reference %.9g\n", $vals[$i - 1], $d, $dev, $got[$i], $a); }
        $bad += $off;
    }
}
echo $bad ? "$bad values differ\n" : "every value the reference's\n";
?>
--EXPECT--
every value the reference's
