--TEST--
ggml (cleanup 11): a MatMul over a captured device tensor reads the tensor's values as they are when it runs: the transposed weight the plan made on the host from it is made again after a run into the tensor or a write by PHP (before: the plan, cached by program and tensor, kept the values of its first run, also for a fresh graph and a fresh project); only the weights whose tensor was written are made again (plan_info weights_refilled); two graphs over different tensors of one shape and dtype do not share the first one's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Contiguous, Graph, Input, MatMul, Mul, Project, RmsNorm};
$S = 64;
$ones = fn(float $v, array $shape) => Buffer::fromString(str_repeat(pack('f', $v), array_product($shape)))->view(DType::Float32, $shape);
$f = fn($t) => (float)(is_array($v = $t->toArray()[0]) ? $v[0] : $v);
$refilled = fn($p, $g) => array_sum(array_map(fn($pl) => $pl['backend_info']['weights_refilled'] ?? 0, $p->stats($g)['plans']));
foreach (Skein\backends()['ggml'] as $dev) {
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $W = $p->compute(new Contiguous($ones(1.0, [$S, $S])));
    $x = new Input('x', DType::Float32, [1, $S]);
    $g = new Graph(['y' => new MatMul($x, $W)]);
    $in = ['x' => $ones(1.0, [1, $S])];
    $r = [$f($p->compute($g, $in)[0]), $f($p->compute($g, $in)[0])];
    $n0 = $refilled($p, $g);
    $r[] = $n0 === 0 ? 'unwritten:none-refilled' : "unwritten:REFILLED-$n0";                              // nothing written: nothing made again
    $s = new Input('s', DType::Float32, [$S, $S]);
    $p->computeInto(new Graph(['y' => $s * 2.0]), ['y' => $W], ['s' => $ones(1.0, [$S, $S])]);   // a run writes it
    $r[] = $f($p->compute($g, $in)[0]);                                       // same graph
    $n1 = $refilled($p, $g);
    $r[] = $f($p->compute($g, $in)[0]);
    $r[] = $refilled($p, $g) === $n1 ? 'not-again' : 'REFILLED-AGAIN';        // not again while it is not written
    $W[0][0] = 5.0;                                                           // PHP writes it
    $r[] = $f($p->compute($g, $in)[0]);
    $g2 = new Graph(['y' => new MatMul($x, $W)]);
    $r[] = $f($p->compute($g2, $in)[0]);                                      // a fresh graph
    $r[] = $f((new Project(backend: 'ggml', options: ['device' => $dev]))->compute($g2, $in)[0]);   // a fresh project
    // two tensors of one shape and dtype, two graphs: each its own values
    $A = $p->compute(new Contiguous($ones(2.0, [$S, $S])));
    $B = $p->compute(new Contiguous($ones(3.0, [$S, $S])));
    $r[] = $f($p->compute(new Graph(['y' => new MatMul($x, $A)]), $in)[0]) . '-' . $f($p->compute(new Graph(['y' => new MatMul($x, $B)]), $in)[0]);
    // a weight the plan made from the tensor in another way: RmsNorm's w + 1 (offset), and a folded one (a captured tensor times a constant, folded when the plan is made)
    $V = $p->compute(new Contiguous($ones(1.0, [$S])));
    $gn = new Graph(['y' => new RmsNorm($x, $V, 1e-6, true)]);
    $Q = $p->compute(new Contiguous($ones(1.0, [$S, $S])));
    $gq = new Graph(['y' => new MatMul($x, new Mul($Q, 2.0))]);
    $o = [round($f($p->compute($gn, $in)[0]), 3), $f($p->compute($gq, $in)[0])];
    $vv = new Input('v', DType::Float32, [$S]);
    $p->computeInto(new Graph(['y' => $vv * 3.0]), ['y' => $V], ['v' => $ones(1.0, [$S])]);
    $p->computeInto(new Graph(['y' => $s * 3.0]), ['y' => $Q], ['s' => $ones(1.0, [$S, $S])]);
    $o[] = round($f($p->compute($gn, $in)[0]), 3);
    $o[] = $f($p->compute($gq, $in)[0]);
    $r[] = implode(',', $o);
    echo $dev, ': ', implode(' ', $r), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: 64 64 unwritten:none-refilled 128 128 not-again 131 131 131 128-192 2,128,4,384\n)*ggml-[a-z]+:\d+: 64 64 unwritten:none-refilled 128 128 not-again 131 131 131 128-192 2,128,4,384
