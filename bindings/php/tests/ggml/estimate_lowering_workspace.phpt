--TEST--
placement (widen round 12): the estimate counts what the ggml plugin's lowering of a step makes beyond the program's values (its step_workspace():
a check translation of the program per device, each value as ggml's allocator lays it out) and each value's padding to the device's
alignment. A take() along an axis other than the first copies its operand with the axis moved and the rows back; a select() is a
concatenation of both operands; small values are padded to 128 bytes on ggml-cuda. The memory gate's CNN (strided pooling: takes and
selects of a few KB) held 1.47 times its estimate on the card; the 24 bytes per operation that stood for the padding are gone
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Add, Graph, Input, Less, Maximum, Mul, Project, Sum, Take, Where};
$rand = fn(array $s) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37), range(1, array_product($s)))))->view(DType::Float32, $s);
$x = new Input('x', DType::Float32, [4, 8, 16, 16]);
$ix = Buffer::fromString(pack('q*', 0, 2, 4, 6, 8, 10, 12, 14))->view(DType::Int64, [8]);
$h = new Take(new Take($x, $ix, 2), $ix, 3);
$y = new Where(new Less($h, 0.0), new Mul($h, 0.1), $h);
$s = $y;
for ($i = 0; $i < 40; $i++) $s = new Add(new Sum($s), $i);   // (scalars: 4 bytes each, padded to the device's alignment)
$g = new Graph(['y' => $y, 's' => $s]);
$in = ['x' => $rand([4, 8, 16, 16])];
foreach (Skein\backends()['ggml'] as $d) {
    if (!in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)) continue;
    $p = new Project(backend: 'auto', options: ['devices' => ["ggml:$d"]]);
    $p->compute($g, $in);
    $pl = $p->placement($g, $in);
    $st = $pl['stages'][0]; $r = $pl['ran'][0];
    $est = $st['weights'] + $st['state'] + $st['activations'];
    printf("%s: the lowering's values counted: %s; the estimate an upper bound: %s; within twice: %s\n", $d, var_export($st['acts_decomp'] > 0, true),
        var_export($r['backend_bytes'] + $st['state'] <= $est, true), var_export(2 * ($r['backend_bytes'] + $st['state']) >= $est, true));
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  est %d (acts %d, decomp %d), held %d\n", $est, $st['activations'], $st['acts_decomp'], $r['backend_bytes'] + $st['state']);
}
?>
--EXPECTREGEX--
(ggml-c(uda|pu):0: the lowering's values counted: true; the estimate an upper bound: true; within twice: true\n?)+
