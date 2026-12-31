--TEST--
Project options: a key no backend reads is an error naming it and the accepted keys (a misspelled matmul_precision was ignored); policy keys and each backend's own keys are accepted
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Neg, Project};
$g = new Graph(['y' => new Neg(new Input('x', DType::Float32, [4]))]);
$in = ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])];
$cpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cpu')))[0] ?? Skein\backends()['ggml'][0];
function attempt(string $label, array $args, Graph $g, array $in): void {
    try { (new Project(...$args))->compute($g, $in); echo "$label: ok\n"; }
    catch (Throwable $e) { $m = $e->getMessage(); echo "$label: ", get_class($e), ' ', str_contains($m, "no option '") ? 'names the key' : "(message: $m)", str_contains($m, 'accepted:') ? ', lists the accepted' : '', str_contains($m, 'matmul_precision') ? ', matmul_precision among them' : '', "\n"; }
}
attempt('reference, matmul_precision', ['backend' => 'reference', 'options' => ['matmul_precision' => 'highest']], $g, $in);
attempt('reference, misspelled', ['backend' => 'reference', 'options' => ['matmul_precison' => 'highest']], $g, $in);
attempt('ggml, its own keys', ['backend' => 'ggml', 'options' => ['device' => $cpu, 'threads' => 1, 'matmul_precision' => 'highest', 'async_min_ns' => 0]], $g, $in);
attempt('ggml, misspelled', ['backend' => 'ggml', 'options' => ['device' => $cpu, 'matmul_precison' => 'highest']], $g, $in);
attempt('any backend, misspelled', ['options' => ['matmul_precison' => 'highest']], $g, $in);
?>
--EXPECT--
reference, matmul_precision: ok
reference, misspelled: ValueError names the key, lists the accepted, matmul_precision among them
ggml, its own keys: ok
ggml, misspelled: ValueError names the key, lists the accepted, matmul_precision among them
any backend, misspelled: ValueError names the key, lists the accepted, matmul_precision among them
