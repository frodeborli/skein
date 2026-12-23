--TEST--
ggml: a device tensor reaches the host bit for bit through the pinned staging slots (compiler round 11: each 64 MiB piece copied to a slot by an asynchronous copy while the piece before it is copied out by the host's threads; 1.2 GB/s became 6.3 GB/s from an RTX 3090): fewer bytes than a MiB (the direct copy), a MiB, a piece and four bytes, and 302 MB (more than the four slots hold: they are used again), each MiB different; a BFloat16 tensor (held in Float32 on the device, converted on the host); SKEIN_TIMING names each read that went through the slots (four a device that has them, never the one under a MiB)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_TIMING=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};

mt_srand(11);
$block = pack('g*', ...array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * 8, range(1, 262144)));
$make = function (int $bytes) use ($block) {   // every MiB differs (the block rotated by another offset): a piece in the wrong place shows
    $s = '';
    for ($i = 0; strlen($s) < $bytes; $i++) { $o = 4 * (($i * 7919) % 262144); $s .= substr($block, $o) . substr($block, 0, $o); }
    return substr($s, 0, $bytes);
};
$sizes = ['under a MiB' => (1 << 20) - 4, 'a MiB' => 1 << 20, 'a piece and four bytes' => (64 << 20) + 4, '302 MB' => 302 << 20];
foreach (Skein\backends()['ggml'] as $dev) {
    $D = new Skein\ggml\Device($dev);
    $res = [];
    foreach ($sizes as $what => $n) {
        $bytes = $make($n);
        $d = Buffer::fromString($bytes)->view(DType::Float32, [$n / 4])->to($D);
        $res[] = $what . ($d->to(CpuDevice::get())->buffer->toString() === $bytes ? ' bit for bit' : ' DIFFERS');
        unset($d, $bytes);
    }
    // BFloat16: 2^20 values of 2 bytes, held as Float32 on the device (4 MiB read, converted on the host)
    $bf = '';
    for ($i = 0; $i < (1 << 20); $i++) $bf .= pack('v', 0x3c00 + ($i * 37) % 2048);
    $d = Buffer::fromString($bf)->view(DType::BFloat16, [1024, 1024])->to($D);
    $res[] = 'BFloat16' . ($d->to(CpuDevice::get())->buffer->toString() === $bf ? ' bit for bit' : ' DIFFERS');
    echo "$dev: ", implode(', ', $res), "\n";
}
?>
--EXPECTREGEX--
(((\[timing\] ggml: (1048576|67108868|316669952|2097152) bytes read from ggml-[a-z]+:\d+ through pinned staging\n){4})?ggml-[a-z]+:\d+: under a MiB bit for bit, a MiB bit for bit, a piece and four bytes bit for bit, 302 MB bit for bit, BFloat16 bit for bit\n?)+
