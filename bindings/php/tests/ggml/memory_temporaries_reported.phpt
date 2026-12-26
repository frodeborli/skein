--TEST--
ggml-cuda (cleanup 3): what the card holds besides the plans' buffers is reported, measured: the device's temporaries (ggml-cuda's pools, cuBLAS's workspaces, kernels loaded, CUDA graphs) and its fixed part (the CUDA context), in placement() and Project::memory(); the card holds stable + temporary + temporaries + fixed to within 10%. Before, neither was reported anywhere: the memory gate's qwen3-0.6b training rows held 1.8 .. 2.5 GB more than any report, Qwen4-35B-A3B about 4.5 GB (issue #29)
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
$K = 4096; $M = 8192;
$W = Buffer::fromString(str_repeat(pack('v', 0x3400), $K * $K))->view(DType::Float16, [$K, $K]);
$g = new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, [$M, $K])), $W)]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * $M))->view(DType::Float32, [$M, $K])];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
$y = $p->compute($g, $in)[0];
echo "value: ", $y->to(Buffers\CpuDevice::get())->toArray()[0][0], "\n";
unset($y);
$s = $p->placement($g)['stages'][0];
echo "reported: temporaries ", is_int($s['temporaries'] ?? null) ? 'yes' : 'no', ", fixed ", is_int($s['fixed'] ?? null) ? 'yes' : 'no', "\n";
echo "temporaries hold the Float16 activation (64 MiB) at least: ", ($s['temporaries'] ?? 0) >= 64 << 20 ? 'yes' : 'no', "\n";
echo "fixed is a CUDA context (over 64 MiB): ", ($s['fixed'] ?? 0) > 64 << 20 ? 'yes' : 'no', "\n";
$rows = array_values(array_filter(array_merge(...array_map(fn($h) => array_values($h['memory'] ?? []), $p->memory()['graphs'] ?? [])), fn($r) => ($r['device'] ?? '') === 'ggml-cuda:0'));
// (cleanup 9: the fixed part is reported once, at the device, and the graphs' rows leave it out: memory_fixed_once.phpt)
echo "memory(): ", isset($rows[0]) && $rows[0]['temporaries'] === $s['temporaries'] && !array_key_exists('fixed', $rows[0]) ? 'the same' : 'not the same: ' . json_encode($rows), "\n";
$rep = ($s['stable'] + $s['temporary'] + ($s['temporaries'] ?? 0) + ($s['fixed'] ?? 0)) / 1048576;
$c = $card();
printf("card / reported within 0.9 .. 1.1: %s\n", $c > 0.9 * $rep && $c < 1.1 * $rep ? 'yes' : sprintf('no (card %.0f MiB, reported %.0f MiB)', $c, $rep));
?>
--EXPECT--
value: 1024
reported: temporaries yes, fixed yes
temporaries hold the Float16 activation (64 MiB) at least: yes
fixed is a CUDA context (over 64 MiB): yes
memory(): the same
card / reported within 0.9 .. 1.1: yes
