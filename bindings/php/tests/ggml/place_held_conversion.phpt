--TEST--
placement (archs round 10): a captured tensor's conversion held on a GPU for another graph of the project (a Q8_0 weight dequantised to
Float32: the plugin's weight cache gives every plan the same one) costs a new graph nothing there, and takes its converted size of the GPU.
Counted as the Q8_0 bytes held and the Float32 copy as new weights, a second graph that reads the dequantised weight and 25 MB more did not
fit the GPU beside the first and ran on the CPU
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip needs php-skein'); $d = Skein\backends()['ggml'] ?? []; if (!in_array('ggml-cuda:0', $d)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
error_reporting(E_ALL & ~E_NOTICE);   /* (the profile's fingerprint is not this machine's: a notice) */
putenv('SKEIN_PROFILE=' . dirname(__DIR__, 4) . '/tools/placement-skew-profile.json');   /* (with none, every operation fits the GPU) */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh, Cast, Quantized};
$n = 4096;   // Q8_0 17.8 MB, Float32 67.1 MB
$row = ''; for ($b = 0; $b < $n / 32; $b++) $row .= pack('v', 0x2000) . pack('c*', ...array_map(fn($i) => ($i * 7 + $b) % 100 - 50, range(0, 31)));
$bytes = str_repeat($row, $n);
$q = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$n, $n]);
$w3 = Buffer::fromString(str_repeat(pack('f', 0.001), $n * 1536))->view(DType::Float32, [$n, 1536]);   // 25.2 MB
$x = new Input('x', DType::Float32, ['batch', $n]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.5), 2 * $n))->view(DType::Float32, [2, $n])];
// the two graphs in a project whose ggml-cuda:0 is capped at $mib MiB; $same: the second reads the first's weight, else another of the same size
$run = function (int $mib, bool $same) use ($q, $bytes, $n, $w3, $x, $in) {
    $q2 = $same ? $q : new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$n, $n]);
    $p = new Project(backend: 'auto', numerics: 'exact', options: ['devices' => ['ggml:ggml-cuda:0' => $mib * 1048576, 'reference:cpu']]);
    $a = new Graph(['y' => new Tanh(new MatMul($x, new Cast($q, DType::Float32)))]);
    $b = new Graph(['y' => new Tanh(new MatMul(new Tanh(new MatMul($x, new Cast($q2, DType::Float32))), $w3))]);
    $p->compute($a, $in);
    $y = @$p->compute($b, $in);   /* (without the fix: the warning that the products run on the CPU) */
    // where each graph ran: the devices that hold its plan (the project's memory rows)
    $on = [];
    foreach ($p->memory()['graphs'] as $i => $row) $on[$i] = array_keys(array_filter($row['memory'] ?? [], fn($m) => $m['total'] > 0));
    return [$on, $y];
};
$card = fn(array $on) => ($on[0] ?? []) === ['ggml:ggml-cuda:0'] && ($on[1] ?? []) === ['ggml:ggml-cuda:0'];
// (backlog sprint) a GPU with room for the second graph beside the first when it reads ANOTHER weight of the same size: the smallest such cap,
// found by halving (4 MiB), and 8 MiB more. A fixed cap (818 MiB, from the 3090) cannot do on another card: the backend's own part differs (a
// CUDA context of 748 MiB on an RTX PRO 6000, about 300 on the 3090). Reading the first graph's weight, the second fits there too: the weight held for
// the first costs it nothing. Before the fix it needed 63 MiB more than with another weight (black: 943 against 878 MiB; the 3090: 489 against 427),
// the held conversion's credit taken back by the layout's lower bound, and ran on the CPU
[$lo, $hi] = [256, 4096];
if (!$card($run($hi, false)[0])) die("the second graph with another weight does not fit even at $hi MiB\n");
while ($hi - $lo > 4) { $m = intdiv($lo + $hi, 2); if ($card($run($m, false)[0])) $hi = $m; else $lo = $m; }
[$on, $y] = $run($hi + 8, true);
foreach (['first', 'second'] as $i => $k) printf("%s graph: %s\n", $k, !empty($on[$i]) ? implode(' > ', $on[$i]) : 'reference:cpu');
$y = is_array($y) ? reset($y) : $y;
printf("y: %s\n", abs($y->toArray()[1][1535]) > 0 ? 'computed' : 'wrong');
?>
--EXPECT--
first graph: ggml:ggml-cuda:0
second graph: ggml:ggml-cuda:0
y: computed
