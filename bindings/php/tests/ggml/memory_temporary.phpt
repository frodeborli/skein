--TEST--
placement (memory round, step 3): temporary memory is a guess before a graph has run and what its backend measured after; a guess does not refuse a run
on a device that has no cap (a graph bounded at a size no card holds, run at a small one: before, refused), and a stage whose weights alone do not fit is refused
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Exp, Project};
$K = 4096;
$W = Buffer::fromString(str_repeat(pack('f', 0.25), $K * $K))->view(DType::Float32, [$K, $K]);   // 64 MB
// n rows of 16 KB, bounded so that one value alone is twice the largest card's memory (the input, its Exp and the product: more than any
// card holds, whatever the card; a fixed 2^20 rows was held by black's 96 GB once a Float32 product no longer counted conversions ggml-cuda does not make), run at 16
$card = max(array_map(fn($d) => $d['memory_bytes'], array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !$d['host_accessible'])));
$bound = 1 << (int)ceil(log(2 * $card / ($K * 4), 2));
$g = (new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, ['n', $K])), $W)]))->withDimensions(['n' => [1, 16, $bound]]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * 16))->view(DType::Float32, [16, $K])];
$mb = fn($b) => round($b / 1048576);
$gb = 1 << 30;

$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);   // (a placement: a project listing one device runs on it as it is)
$before = $p->placement($g)["stages"][0];   // (without inputs: the report planned for the graph's bound; with them, since cleanup 9, at the shapes given)
echo "before: ", $before['target'], " ", $before['temporary_source'], " relaxed ", $before['relaxed'] ? "yes" : "no", " guess above 24 GB: ", $before['temporary'] > 24 * $gb ? "yes" : "no", "\n";
echo "value: ", $p->compute($g, $in)[0]->toArray()[0][0], "\n";
$after = $p->placement($g)["stages"][0];   // (the plan of the last run)
echo "after: ", $after['target'], " ", $after['temporary_source'], "\n";
echo "measured below 1 GB: ", $after['temporary'] < $gb ? "yes" : "no", "; above the 256 KB of one value: ", $after['temporary'] >= 256 << 10 ? "yes" : "no", "\n";
echo "stable is the weights: ", $mb($after['stable']), " MB\n";
// planned again, the measured figure is the plan's
$again = $p->placement($g)["stages"][0];
echo "same again: ", $again['temporary'] === $after['temporary'] ? "yes" : "no", "\n";

// a cap the weights do not fit (what the backend keeps for itself leaves nothing): refused whatever the guess
$p2 = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => '300M']]);
try { $p2->compute($g, $in); echo "ran\n"; } catch (Skein\DoesNotFitException) { echo "refused\n"; }
?>
--EXPECT--
before: ggml:ggml-cuda:0 guess relaxed yes guess above 24 GB: yes
value: 1024
after: ggml:ggml-cuda:0 measured
measured below 1 GB: yes; above the 256 KB of one value: yes
stable is the weights: 64 MB
same again: yes
refused
