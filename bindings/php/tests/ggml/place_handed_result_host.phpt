--TEST--
placement (compiler round 17): a GPU stage's result that only stages on other devices read is computed into host memory, not kept in the GPU's. Kept there (a device tensor per result, the same every run) it stayed on the card between runs beside the stage's working memory, counted by no plan: a Qwen3-0.6B training step capped at 12.31 GB whose updates run on the CPU held 1.5 GB of gradients so, on a card planned to hold 9.53 GB. Here two 64 MB results go from the GPU to ggml-cpu:0: after two runs the process holds on the card what the plan says the stage does (192 MB: its copy of the input and its working memory), not 128 MB more. A result that a later stage on the same GPU reads too stays in the GPU's memory, and the results are the same
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$g = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda')));
if (!$g || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda and ggml-cpu:0');
if (!preg_match('/^\d+, *\d+/m', (string)@shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null') . "\n0, 0")) die('skip needs nvidia-smi'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Tanh, Exp, Sub, Mul, Maximum};
$gpu = 'ggml:' . array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')))[0];
$cpu = 'ggml:ggml-cpu:0';
/* what this process holds on the card, as the driver counts it */
$held = function () { foreach (explode("\n", (string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits')) as $l) { $f = array_map('trim', explode(',', $l)); if (count($f) == 2 && (int)$f[0] === getmypid()) return (int)$f[1] * 1048576; } return 0; };
$N = 1 << 24;   // 64 MB a value
$x = Buffer::fromString(str_repeat(pack('g*', 0.25, -0.5, 0.75, 1.0), $N >> 2))->view(DType::Float32, [$N]);
$in = new Input('x', DType::Float32, [$N]);
(new Project(backend: 'ggml', options: ['device' => substr($gpu, 5)]))->compute(new Graph(['t' => new Tanh(new Input('s', DType::Float32, [4]))]), ['s' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])]);   // (the device's context is made)
$before = $held();
if (!$before) die("skip: nvidia-smi does not list this process\n");
$g = new Graph(['y' => new Mul(new Sub(new Tanh($in), new Exp($in)), 0.5)]);
$p = new Project(backend: 'auto', options: ['devices' => [$gpu, $cpu], 'pins' => ['tanh' => $gpu, 'exp' => $gpu, 'sub' => $cpu, 'mul' => $cpu]]);
for ($r = 0; $r < 2; $r++) [$y] = array_values($p->compute($g, ['x' => $x]));
$used = $held() - $before;
$pl = $p->placement($g, ['x' => $x]);
$st = $pl['stages'];
echo "stages: ", implode(' | ', array_map(fn($s) => $s['device'] . ' ' . $s['operations'], $st)), "\n";
$plan = $st[0]['state'] + $st[0]['activations'];
echo "the card holds what the plan says: ", $used <= $plan + (16 << 20) ? 'yes' : sprintf('NO: %.0f MiB, the plan %.0f MiB', $used / 1048576, $plan / 1048576), "\n";
printf("handed over a run: %d MB\n", $pl['handover']['bytes_per_run'] >> 20);
$ok = true; foreach ([0.25, -0.5, 0.75, 1.0] as $i => $v) $ok = $ok && abs($y[$N - 4 + $i] - (tanh($v) - exp($v)) * 0.5) < 1e-5;
echo "results: ", $ok ? 'right' : 'WRONG', "\n";
/* a result read on the CPU and by a later stage on the same GPU: tanh | sub | exp, maximum */
$a = new Tanh($in);
$g2 = new Graph(['y' => new Maximum(new Exp(new Sub($a, 0.25)), $a)]);
$p2 = new Project(backend: 'auto', options: ['devices' => [$gpu, $cpu], 'pins' => ['tanh' => $gpu, 'sub' => $cpu, 'exp' => $gpu, 'maximum' => $gpu]]);
for ($r = 0; $r < 2; $r++) [$y] = array_values($p2->compute($g2, ['x' => $x]));
echo "stages: ", implode(' | ', array_map(fn($s) => $s['device'] . ' ' . $s['operations'], $p2->placement($g2, ['x' => $x])['stages'])), "\n";
$ok = true; foreach ([0.25, -0.5, 0.75, 1.0] as $i => $v) $ok = $ok && abs($y[$N - 4 + $i] - max(exp(tanh($v) - 0.25), tanh($v))) < 1e-5;
echo "results: ", $ok ? 'right' : 'WRONG', "\n";
?>
--EXPECT--
stages: ggml-cuda:0 2 | ggml-cpu:0 2
the card holds what the plan says: yes
handed over a run: 128 MB
results: right
stages: ggml-cuda:0 1 | ggml-cpu:0 1 | ggml-cuda:0 2
results: right
