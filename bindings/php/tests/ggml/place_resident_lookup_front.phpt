--TEST--
placement (tp round 2): a second graph of the same weights over two GPUs (no CPU target) takes the split the first one's weights already have,
also when the program starts with a lookup that only the host runs (a token embedding in host memory). The resident cut gave that lookup the
device of the first layer, which may not run it, and failed; the second graph was placed anew around weights the GPUs already held. On lw1
(Llama-3.1-8B BF16 over three L4s) the decode step got 16 interleaved stages holding layers twice, and the next prompt length did not fit
("available: 0.0 KB, 399.6 MB, 341.7 MB")
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$g = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')));
if (count($g) < 2) die('skip needs two ggml GPU devices'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute, Take, Tanh};
[$g0, $g1] = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')));
$K = 1024; $L = 12; $V = 1000;   // twelve layers of 4 MB, a table of 4 MB looked up in
$W = []; for ($l = 0; $l < $L; $l++) $W[] = Buffer::fromString(str_repeat(pack('g*', ...array_map(fn($i) => sin($i * 0.37 + $l) / 64, range(0, $K - 1))), $K))->view(DType::Float32, [$K, $K]);
$E = Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i * 0.013), range(0, $V * $K - 1))))->view(DType::Float32, [$V, $K]);
$mk = function (int $n) use ($W, $E) { $h = new Take($E, new Input('t', DType::Int64, [$n])); foreach ($W as $w) $h = new Tanh(new MatMul($h, new Permute($w, [1, 0]))); return new Graph(['y' => $h]); };
$t = fn(int $n) => Buffer::fromString(pack('q*', ...array_map(fn($i) => ($i * 37) % 1000, range(0, $n - 1))))->view(DType::Int64, [$n]);
/* (compiler round 17) each device's cap from its OWN workspace, asked of a plan on that device alone. It was the larger of the workspaces of
 * one plan over both, for both: that plan has a stage on one device only, so the other device (whose workspace is smaller, or none) was
 * given the first's workspace as room for weights, and held all twelve layers ("1 stages with weights"). The test passed in the gates
 * through what earlier runs had left in the shared cache directory, and failed with an empty one */
/* (cleanup 4) asked after a run of the model on the device: a stage's workspace is what the card holds for ggml beside the plans, its fixed part
 * and temporaries as measured (ggml-cuda's pools and cuBLAS's workspace grow at a plan's first runs), and a cap counts them; asked before any
 * run, the temporaries the first graph's runs then took came out of the 36 MB of room */
$ws = function (string $d) use ($mk, $t) {
    $o = ['devices' => ["ggml:$d"]];
    @(new Project(backend: 'auto', options: $o))->compute($mk(64), ['t' => $t(64)]);
    return max(array_map(fn($s) => $s['workspace'] ?? 0, (new Project(backend: 'auto', options: $o))->placement($mk(1), ['t' => $t(1)])['stages']));
};
$room = 36 * 1048576;   // 9 of the 12 layers a device: the model needs both, and the second graph has room beside the first's weights
$p = new Project(backend: 'auto', options: ['devices' => ["ggml:$g0" => $ws($g0) + $room, "ggml:$g1" => $ws($g1) + $room]]);
$ref = new Project(backend: 'reference');
$same = function ($a, $b) { foreach ($a as $r => $row) foreach ($row as $c => $v) if (abs($v - $b[$r][$c]) > 1e-3) return false; return true; };
$gpuStages = fn(array $pl) => array_values(array_filter($pl['stages'], fn($s) => ($s['weights'] ?? 0) > 0));
$ga = $mk(64);
[$ya] = array_values(@$p->compute($ga, ['t' => $t(64)]));   // (@: the backend's own estimate of a stage beyond the placement's, which counts the held weights again)
$pa = $gpuStages($p->placement($ga, ['t' => $t(64)]));
$gb = $mk(1);   // another program of the same weights (the first stays: its weights stay held)
[$yb] = array_values(@$p->compute($gb, ['t' => $t(1)]));
$pb = $gpuStages($p->placement($gb, ['t' => $t(1)]));
$new = array_sum(array_map(fn($s) => ($s['weights'] ?? 0) - ($s['weights_held'] ?? 0), $pb));
/* (how many stages the first graph gets on the two devices, 2 or 3, follows the measured speeds: not what is tested) */
printf("first: weights on %d devices, results %s\n", count(array_unique(array_column($pa, 'target'))), $same($ya->toArray(), $ref->compute($ga, ['t' => $t(64)])[0]->toArray()) ? 'equal the reference' : 'differ');
printf("second: the first's split: %s; weights new on the GPUs: %s; results %s\n",
    array_column($pa, 'target') === array_column($pb, 'target') ? 'yes' : json_encode(array_column($pb, 'target')),
    $new < 1048576 ? 'none' : sprintf('%.1f MB', $new / 1048576), $same($yb->toArray(), $ref->compute($gb, ['t' => $t(1)])[0]->toArray()) ? 'equal the reference' : 'differ');
?>
--EXPECT--
first: weights on 2 devices, results equal the reference
second: the first's split: yes; weights new on the GPUs: none; results equal the reference
