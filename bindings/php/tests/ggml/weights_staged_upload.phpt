--TEST--
ggml: weights reach the device as they are through the pinned staging slots (widen round 4: four slots of 64 MiB, copies queued on a backend of their own): a 302 MB Float32 weight (more than the slots hold together: they are used again after their copies' events) times an input of 1 comes back bit for bit, also after reside('host') and reside('drop') bring it back; the weights a plan makes on the host (six dense 64 MB weights of 4-bit products under exact numerics, each made while the one before is copied) give the reference backend's products. Every ggml device
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMulNbits};

// a weight of 302 MB whose every MiB differs (a random block, rotated by another offset each MiB): a piece in the wrong place or a slot
// written before its copy left shows
mt_srand(5);
$block = pack('g*', ...array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * 8, range(1, 262144)));
$rows = 8192; $cols = 9216;
$bytes = '';
for ($i = 0, $n = intdiv($rows * $cols * 4, 1 << 20); $i < $n; $i++) { $o = 4 * (($i * 7919) % 262144); $bytes .= substr($block, $o) . substr($block, 0, $o); }
$w = Buffer::fromString($bytes, false)->view(DType::Float32, [$rows, $cols]);   // read-only: a weight
$g = new Graph(['y' => new Input('one', DType::Float32, [1, 1]) * $w]);   // (times an input of 1: the weight itself, computed on the device)
$one = ['one' => Buffer::fromString(pack('g', 1.0))->view(DType::Float32, [1, 1])];

// 4-bit products under exact numerics: each weight made dense on the host (64 MB) when the plan is made
$N = 4096; $K = 4096; $nb = $K / 32;
$x = new Input('x', DType::Float32, [1, $K]);
$outs = [];
for ($l = 0; $l < 6; $l++) {
    $q = Buffer::fromString(random_bytes($N * $K / 2), false)->view(DType::UInt4, [$N, $K]);
    $s = Buffer::fromString(str_repeat(pack('v', 0x2000 + 17 * $l), $N * $nb), false)->view(DType::Float16, [$N, $nb]);
    $z = Buffer::fromString(random_bytes($N * $nb / 2), false)->view(DType::UInt4, [$N, $nb]);
    $outs["y$l"] = new MatMulNbits($x, $q, $s, $z, $N, $K, 32);
}
$gq = new Graph($outs);
$in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5), range(1, $K))))->view(DType::Float32, [1, $K])];
$want = array_map(fn($t) => $t->buffer->toString(), (new Project(backend: 'reference'))->compute($gq, $in));

$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
foreach (Skein\backends()['ggml'] as $dev) {
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $same = $host($p->compute($g, $one)[0]) === $bytes;
    foreach (['host', 'drop'] as $where) {
        $p->reside($g, $where);
        $same = $same && $host($p->compute($g, $one)[0]) === $bytes;
    }
    $pq = new Project(backend: 'ggml', options: ['device' => $dev], prefer: 'accuracy');
    $r = $pq->compute($gq, $in);
    $worst = 0.0;   // (each product's largest difference over its largest value: the sums' order differs from the reference's)
    foreach ($r as $k => $t) {
        $a = unpack('g*', $host($t)); $b = unpack('g*', $want[$k]);
        $d = 0.0; $m = 0.0;
        foreach ($a as $i => $v) { $d = max($d, abs($v - $b[$i])); $m = max($m, abs($b[$i])); }
        $worst = max($worst, $d / $m);
    }
    echo "$dev: the weight ", $same ? 'bit for bit' : 'differs', ' (also brought back), the made weights\' products ', $worst < 1e-5 ? 'as the reference' : "differ (relative $worst)", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: the weight bit for bit \(also brought back\), the made weights' products as the reference\n?)+
