--TEST--
ggml-cuda (cleanup 9): the device's fixed part (the CUDA context, measured once per device and shared by every plan) is reported once, at the device in Project::memory(), and the graphs' rows leave it out: with two graphs on one card the rows and the device's fixed part, with the device's temporaries once, are what the process holds there to within 10% (a reader that summed the graphs counted it twice)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (trim((string)@shell_exec('nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null; echo ok')) === '') die('skip needs nvidia-smi'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Exp, Project};
/* the process's use of the card as the driver counts it (nvidia-smi, MiB) */
$card = function (): float {
    foreach (explode("\n", (string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits')) as $l) {
        $f = array_map('trim', explode(',', $l));
        if (count($f) == 2 && (int)$f[0] == getmypid()) return (float)$f[1];
    }
    return -1;
};
/* exp(x) [M, 4096] by a Float16 weight of 4096 x 4096: ggml-cuda converts the activation to Float16 in its pool and runs cuBLAS */
$K = 2048; $M = 4096;
$W = Buffer::fromString(str_repeat(pack('v', 0x3400), $K * $K))->view(DType::Float16, [$K, $K]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * $M))->view(DType::Float32, [$M, $K])];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
$gs = [];
foreach (['a' => Exp::class, 'b' => \Skein\Tanh::class] as $n => $op) {
    $gs[$n] = new Graph(['y' => new MatMul(new $op(new Input('x', DType::Float32, [$M, $K])), $W)]);
    unset($y); $y = $p->compute($gs[$n], $in)[0];
}
unset($y);
$m = $p->memory();
$dev = array_values(array_filter($m['devices'], fn($d) => str_contains($d['target'], 'ggml-cuda:0')))[0];
$fixed = $dev['held']['fixed'] ?? null;
echo "the device has its fixed part (a CUDA context, over 64 MiB): ", is_int($fixed) && $fixed > 64 << 20 ? 'yes' : 'no', "\n";
$sum = 0; $temps = 0; $rows = 0; $anyFixed = false;
foreach ($m['graphs'] as $g) foreach ($g['memory'] as $r) {
    if (!str_contains($r['device'], 'ggml-cuda:0')) continue;
    $rows++; $anyFixed |= array_key_exists('fixed', $r);
    $sum += $r['weights'] + $r['state'] + $r['working'];
    $temps = max($temps, (int)$r['temporaries']);
}
echo "two graphs' rows: ", $rows === 2 ? 'yes' : "no ($rows)", ", without a fixed part: ", $anyFixed ? 'no' : 'yes', "\n";
$rep = ($sum + $temps + $fixed) / 1048576;
$c = $card();
printf("card / (rows + temporaries + the device's fixed part) within 0.9 .. 1.1: %s\n", $c > 0.9 * $rep && $c < 1.1 * $rep ? 'yes' : sprintf('no (card %.0f MiB, reported %.0f MiB)', $c, $rep));
?>
--EXPECT--
the device has its fixed part (a CUDA context, over 64 MiB): yes
two graphs' rows: yes, without a fixed part: yes
card / (rows + temporaries + the device's fixed part) within 0.9 .. 1.1: yes
