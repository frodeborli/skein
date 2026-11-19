--TEST--
ggml: every device follows the arithmetic and input rules (docs/design/semantics.md, ../backend_rules.inc): float -> int casts as PHP's (int) (Float32 sources: ggml holds Float64 as Float32), % and Remainder, integer errors after compute, stride-0, read-only and transposed tensors as Inputs and as operands; Int64 held as Int32: a cast whose value does not fit 32 bits is an error after the run
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip no ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../backend_rules.inc';
$out = [];
foreach (Skein\backends()['ggml'] as $d) {
    ob_start();
    run_rules(new Skein\Project(backend: 'ggml', options: ['device' => $d]), f64: false, wide_ints: false);
    $x = new Skein\Input('x', Buffers\DType::Float32, [2]);
    try { rules_compute(new Skein\Project(backend: 'ggml', options: ['device' => $d]), new Skein\Cast($x, Buffers\DType::Int64), ['x' => Buffers\Tensor::fromArray([1.5, 1e10], Buffers\DType::Float32)]); echo "Int64 beyond 32 bits: no error\n"; }
    catch (Throwable $e) { echo 'Int64 beyond 32 bits: ', get_class($e), ': ', $e->getMessage(), "\n"; }
    // Bool -> Int32 converts as it is (0 or 1): no temporaries (regression: the wrap of a float cast made several full-size ones for Any()/All()
    // over every gradient, 1.5 GB more on a 0.6B model's training step)
    $pm = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
    $gb = new Skein\Graph(['y' => new Skein\Cast(new Skein\Cast(new Skein\Input('b', Buffers\DType::Float32, [1 << 20]), Buffers\DType::Bool), Buffers\DType::Int32)]);
    $yb = $pm->compute($gb, ['b' => Buffers\Tensor::fromArray(array_map(fn($i) => $i % 3 ? 0.0 : -2.5, range(0, (1 << 20) - 1)), Buffers\DType::Float32)])[0]->to(Buffers\CpuDevice::get())->toArray();
    $w = array_values($pm->memory($gb))[0]['working'];
    echo 'cast Bool to Int32: ', $yb[0] === 1 && $yb[1] === 0 && array_sum($yb) === 349526 ? 'ok' : 'wrong', ', ', $w <= 2 * 4 * (1 << 20) ? 'no temporaries' : "working memory $w bytes", "\n";
    $out[$d] = ob_get_clean();
}
echo count(array_unique($out)) === 1 ? "every device:\n" . reset($out) : print_r($out, true);
?>
--EXPECT--
every device:
cast Float32 to Int32: ok
cast Float32 to Int16: ok
cast Float32 to UInt16: ok
cast Float32 to Int8: ok
cast Float32 to UInt8: ok
cast to Float32 rounds once: ok
max and min of rows of infinities: ok
a BFloat16 and a Float16 constant round once: ok
float %: ok
float Remainder: ok
int %: ok
int Remainder: ok
int % past 2^22: ValueError, past 2^22
int % 0: DivisionByZeroError: Modulo by zero
int ** -1: ValueError: Backend 'ggml' cannot run this graph: step 5 (pow): pow() of integers. To run it anyway, list several devices (a project's devices, or the backend option devices of backend 'auto'): each part then runs on a device that can run it; or use another backend, or change what the message names (for example a dtype this backend holds)
int << -1: ValueError: Backend 'ggml' cannot run this graph: step 5 (bitwise_left_shift): bitwise_left_shift is not translated. To run it anyway, list several devices (a project's devices, or the backend option devices of backend 'auto'): each part then runs on a device that can run it; or use another backend, or change what the message names (for example a dtype this backend holds)
input stride 0: ok
operand stride 0: ok
input read-only: ok
operand read-only: ok
input transposed: ok
operand transposed: ok
Int64 beyond 32 bits: ValueError: cast(): a value does not fit int64 as ggml holds it (32 bits) (1 of them); this run's results are not valid
cast Bool to Int32: ok, no temporaries
