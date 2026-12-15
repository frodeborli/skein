--TEST--
out of memory (memory round): a program on a device that has too little memory free and no other device to go to is refused with
Skein\DoesNotFitException, whichever allocation ran out (the weights, the graph's values at compile, a result in a run), never a RuntimeException,
a crash or an abort of ggml; the failed attempts hold nothing, and the same program runs once the memory is free. A run's out-of-memory in the
plugin ("no memory for a result") was a RuntimeException, and a default project's compile failed so too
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
use Skein\{Graph, Input, MatMul, Project};
$try = function (callable $f): string {
    try { return "ran " . $f(); }
    catch (Throwable $e) { return get_class($e); }
};
$K = 8192;
$W = Buffer::fromString(str_repeat(pack('f', 0.5), $K * $K))->view(DType::Float32, [$K, $K]);   // 256 MB
$gw = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $K]), $W)]);
$iw = ['x' => Buffer::fromString(str_repeat(pack('f', 1.0), $K))->view(DType::Float32, [1, $K])];
[$gv, $iv] = oom_graph(16384);   // 64 MB of weights, values of about 512 MB
$gr = new Graph(['y' => new Skein\Full([2 ** 13, 2 ** 13], 2.0, DType::Float32)]);   // a result of 256 MB, made in the run
$ir = [];
$p = new Project(['ggml:ggml-cuda:0']);
$held = oom_hog(1 << 20);
echo "free ", oom_free() < (64 << 20) ? "little" : "much", "\n";
echo "result: ", $try(fn() => $p->compute($gr, $ir)[0]->toArray()[0][0]), "\n";
echo "weights: ", $try(fn() => $p->compute($gw, $iw)[0]->toArray()[0][0]), "\n";
echo "values: ", $try(fn() => $p->compute($gv, $iv)[0]->toArray()[0][0]), "\n";
echo "weights again: ", $try(fn() => $p->compute($gw, $iw)[0]->toArray()[0][0]), "\n";
$free = oom_free();
$held = [];
echo "device: ", oom_free() > $free + (512 << 20) ? "memory back" : "held", "\n";
echo "weights: ", $try(fn() => $p->compute($gw, $iw)[0]->toArray()[0][0]), "\n";
echo "values: ", $try(fn() => $p->compute($gv, $iv)[0]->toArray()[0][0]), "\n";
echo "result: ", $try(fn() => $p->compute($gr, $ir)[0]->toArray()[0][0]), "\n";
?>
--EXPECT--
free little
result: Skein\DoesNotFitException
weights: Skein\DoesNotFitException
values: Skein\DoesNotFitException
weights again: Skein\DoesNotFitException
device: memory back
weights: ran 4096
values: ran 1024
result: ran 2
