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
// a GPU with room for the dequantised weight and the 25 MB beside it, not for the weight twice
// (compiler round 8, decision 45: and for the 128 MiB of working memory the plan holds on ggml-cuda, which dequantises the weight in the graph
// (the rows gathered to Float32, and their transposed copy). The cap was 690 MiB: the plan's own figure does not fit it, and it never did:
// both graphs RAN on reference:cpu there, and placement() afterwards, an estimate that did not count the plan's values, said ggml-cuda.
// Both fit from 805 MiB; the weight counted twice would need 869)
$p = new Project(backend: 'auto', numerics: 'exact', options: ['devices' => ['ggml:ggml-cuda:0' => 818 * 1048576, 'reference:cpu']]);
$a = new Graph(['y' => new Tanh(new MatMul($x, new Cast($q, DType::Float32)))]);
$b = new Graph(['y' => new Tanh(new MatMul(new Tanh(new MatMul($x, new Cast($q, DType::Float32))), $w3))]);
$p->compute($a, $in);
$y = @$p->compute($b, $in);   /* (without the fix: the warning that the products run on the CPU) */
$y = is_array($y) ? reset($y) : $y;
// where each graph ran: the devices that hold its plan (the project's memory rows). placement() of a graph with no inputs, as this asked, plans it at unknown
// sizes: a plan no run uses, which the context's plan cache used to give back from the runs' (the plan of a graph lived on after it, cleanup 12), and which says
// the CPU
$rows = $p->memory()['graphs'];
foreach (['first', 'second'] as $i => $k) {
    $on = array_keys(array_filter($rows[$i]['memory'] ?? [], fn($m) => $m['total'] > 0));
    printf("%s graph: %s\n", $k, $on ? implode(' > ', $on) : 'reference:cpu');
}
printf("y: %s\n", abs($y->toArray()[1][1535]) > 0 ? 'computed' : 'wrong');
?>
--EXPECT--
first graph: ggml:ggml-cuda:0
second graph: ggml:ggml-cuda:0
y: computed
