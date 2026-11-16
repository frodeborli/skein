--TEST--
ggml: every device follows the arithmetic and input rules (docs/design/semantics.md, ../backend_rules.inc): float -> int casts as PHP's (int) (Float32 sources: ggml holds Float64 as Float32), % and Remainder, integer errors after compute, stride-0, read-only and transposed tensors as Inputs and as operands; Int64 held as Int32: a cast whose value does not fit 32 bits is an error after the run
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip no ggml plugin'); ?>
--FILE--
<?php
require __DIR__ . '/../backend_rules.inc';
$out = [];
foreach (Skein\backends()['ggml'] as $d) {
    ob_start();
    run_rules(new Skein\Project(backend: 'ggml', options: ['device' => $d]), f64: false, wide_ints: false);
    $x = new Skein\Input('x', Buffers\DType::Float32, [2]);
    try { rules_compute(new Skein\Project(backend: 'ggml', options: ['device' => $d]), new Skein\Cast($x, Buffers\DType::Int64), ['x' => Buffers\Tensor::fromArray([1.5, 1e10], Buffers\DType::Float32)]); echo "Int64 beyond 32 bits: no error\n"; }
    catch (Throwable $e) { echo 'Int64 beyond 32 bits: ', get_class($e), ': ', $e->getMessage(), "\n"; }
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
float %: ok
float Remainder: ok
int %: ok
int Remainder: ok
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
