--TEST--
ggml-cuda: cuBLAS's handle and its 4 MiB workspace are made when the plugin makes a device's backend (for the runs' instance and the precision probes' instance), with the error returned, so a Float32 product on a card filled after the device started computes or does not fit, and the process goes on. ggml-cuda makes them at a backend's first product through cuBLAS, under CUBLAS_CHECK and CUDA_CHECK: with 3 MiB left that product failed ("ggml: the graph failed (-1)"), and ggml aborts the process where its abort is not caught. (compiler 4, same fix) The product's own kernel (the Float32 product staged in Float16, gemm_f16.cu) then found no memory for its scratch and the run failed with "the graph failed (-1)" at 2 MiB free: every own kernel's device allocation (a scratch buffer, its cuBLAS handle) now notes a failure, and the run fails as out of memory (DoesNotFitException, what the sizing knows). The card is filled by this process's own results (Full plans: no product)
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Full, Project};

$held = oom_hog(2 << 20);   // (the device started by the first of these plans; then filled until 2 MiB at most are free)
echo "the card is full: ", oom_free() <= (3 << 20) ? 'yes' : 'no (' . intdiv(oom_free(), 1 << 20) . ' MiB free)', "\n";
$p = new Project(['ggml:ggml-cuda:0']);
$a = Buffer::fromString(str_repeat(pack('f', 0.5), 64 * 256))->view(DType::Float32, [64, 256]);
try {
    $r = $p->compute(new Graph(['y' => new MatMul(new Input('a', DType::Float32, [64, 256]), new Full([256, 64], 1.0, DType::Float32))]), ['a' => $a])[0];
    $v = $r->to(Buffers\CpuDevice::get())->toArray()[0][0];
    echo $v == 128 ? "the product computed or did not fit\n" : "the product computed $v\n";
} catch (Skein\DoesNotFitException $e) { echo "the product computed or did not fit\n"; }
catch (Throwable $e) { echo "the product failed: ", get_class($e), ": ", substr($e->getMessage(), 0, 200), "\n"; }
unset($held);
echo "after: ", $p->compute(new Graph(['y' => new MatMul(new Input('a', DType::Float32, [64, 256]), new Full([256, 64], 1.0, DType::Float32))]), ['a' => $a])[0]->to(Buffers\CpuDevice::get())->toArray()[0][0], "\n";
?>
--EXPECT--
the card is full: yes
the product computed or did not fit
after: 128
