--TEST--
tensors of 9 to 16 axes (ext-buffers allows 16, Skein 8) through every entry point: Input (shape, default, compute), operands on either side, compound assignment, operation classes, Skein\Tensor, Parameter (and assign), a TensorAggregate's getShape() and getTensor(), computeInto, Graph outputs, withInputs, a chain's start, tap, grad, quantize_blocks, Quantized, copy_into, save, views (reshape, broadcast), a DLPack import, eager mode, the loaders (.npy, safetensors): each is the ValueError "Skein supports up to 8 dimensions; reshape first", never an overrun (regression: Parameter of 14+ axes overran its dimensions and crashed; an Input's default was not checked)
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Parameter, Project, Add, Quantized, Expression};

final class Agg implements Buffers\TensorAggregate {
    public function __construct(private array $shape, private Tensor $t) {}
    public function getTensor(): Tensor { return $this->t; }
    public function getDType(): DType { return DType::Float32; }
    public function getShape(): Buffers\Shape { return new Buffers\Shape($this->shape); }
}
function E(callable $f): string { try { $r = $f(); return 'no error: ' . get_debug_type($r); } catch (Throwable $e) { return $e instanceof ValueError && str_contains($e->getMessage(), 'Skein supports up to 8 dimensions; reshape first') ? 'ValueError, reshape first' : get_class($e) . ': ' . $e->getMessage(); } }
$dir = sys_get_temp_dir() . '/skein-nd-' . getmypid(); @mkdir($dir);
foreach ([9, 12, 16] as $n) {   /* (ext-buffers allows 16 axes, Skein 8) */
    $shape = array_fill(0, $n, 1); $shape[$n - 1] = 2;
    $t = (new Buffer(8))->view(DType::Float32, $shape);
    $t2 = Tensor::fromArray([1.0, 2.0], DType::Float32);
    $x = new Input('x', DType::Float32, [2]);
    $cases = [
        'Input shape' => fn() => new Input('a', DType::Float32, $shape),
        'Input default' => fn() => new Input('a', default: $t),
        'compute input' => fn() => (new Input('a'))->compute(['a' => $t]),
        'graph input' => fn() => (new Graph(['y' => $x * 2.0]))->compute(['x' => $t]),
        'operand right' => fn() => $x + $t,
        'operand left' => fn() => $t + $x,
        'compound' => function () use ($x, $t) { $y = $x; $y += $t; return $y; },
        'class operand' => fn() => new Add($x, $t),
        'Skein\Tensor' => fn() => new Skein\Tensor($t),
        'Parameter' => fn() => new Parameter($t, 'p'),
        'Parameter assign' => fn() => (new Parameter($t2, 'q'))->assign($t),
        'aggregate shape' => fn() => $x + new Agg($shape, $t),
        'aggregate tensor' => fn() => ($x + new Agg([2], $t))->compute(['x' => $t2]),
        'computeInto' => fn() => ($x * 2.0)->computeInto($t, ['x' => $t2]),
        'project computeInto' => fn() => Skein\Project::default()->computeInto(new Graph(['y' => $x * 2.0]), ['y' => $t], ['x' => $t2]),
        'graph output' => fn() => new Graph(['y' => $t]),
        'withInputs' => fn() => ($x * 2.0)->withInputs(['x' => $t]),
        'chain start' => fn() => Expression::of($t),
        'tap' => fn() => Skein\tap($t, 'l'),
        'grad wrt' => fn() => Skein\grad($x * $t2, [$t]),
        'quantize_blocks' => fn() => Skein\quantize_blocks($t, 'q8_0'),
        'Quantized' => fn() => new Quantized($t, 'q8_0', [32]),
        'copy_into' => fn() => Skein\copy_into($t, $t),
        'save' => fn() => Skein\save(['a' => $t], "$dir/a.safetensors"),
        'view (reshape)' => fn() => $x + $t2->reshape($shape),
        'view (broadcast)' => fn() => $x + $t2->broadcastTo($shape),
        'dlpack import' => fn() => $x + bgt_dlpack_tensor($n),
        'eager' => function () use ($t) { Skein\eager('reference'); try { return (new Input('e', DType::Float32, [2])) + $t; } finally { Skein\eager(null); } },
    ];
    foreach ($cases as $what => $f) echo "$n $what: ", E($f), "\n";
    // loaders: an .npy with $n axes
    $hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" . implode(', ', $shape) . "), }";
    $hdr .= str_repeat(' ', 63 - (strlen($hdr) + 10) % 64) . "\n";
    file_put_contents("$dir/n.npy", "\x93NUMPY\x01\x00" . pack('v', strlen($hdr)) . $hdr . pack('g*', 1, 2));
    echo "$n load npy: ", E(fn() => Skein\load("$dir/n.npy")), "\n";
    echo "$n tensors_info npy: ", E(fn() => Skein\tensors_info("$dir/n.npy")), "\n";
    file_put_contents("$dir/n.safetensors", (function () use ($shape) { $h = json_encode(['a' => ['dtype' => 'F32', 'shape' => $shape, 'data_offsets' => [0, 8]]]); $h .= str_repeat(' ', (8 - strlen($h) % 8) % 8); return pack('P', strlen($h)) . $h . pack('g*', 1, 2); })());
    echo "$n load safetensors: ", E(fn() => Skein\load("$dir/n.safetensors")), "\n";
}
array_map('unlink', glob("$dir/*")); rmdir($dir);
?>
--EXPECT--
9 Input shape: ValueError, reshape first
9 Input default: ValueError, reshape first
9 compute input: ValueError, reshape first
9 graph input: ValueError, reshape first
9 operand right: ValueError, reshape first
9 operand left: ValueError, reshape first
9 compound: ValueError, reshape first
9 class operand: ValueError, reshape first
9 Skein\Tensor: ValueError, reshape first
9 Parameter: ValueError, reshape first
9 Parameter assign: ValueError, reshape first
9 aggregate shape: ValueError, reshape first
9 aggregate tensor: ValueError, reshape first
9 computeInto: ValueError, reshape first
9 project computeInto: ValueError, reshape first
9 graph output: ValueError, reshape first
9 withInputs: ValueError, reshape first
9 chain start: ValueError, reshape first
9 tap: ValueError, reshape first
9 grad wrt: ValueError, reshape first
9 quantize_blocks: ValueError, reshape first
9 Quantized: ValueError, reshape first
9 copy_into: ValueError, reshape first
9 save: ValueError, reshape first
9 view (reshape): ValueError, reshape first
9 view (broadcast): ValueError, reshape first
9 dlpack import: ValueError, reshape first
9 eager: ValueError, reshape first
9 load npy: ValueError, reshape first
9 tensors_info npy: ValueError, reshape first
9 load safetensors: ValueError, reshape first
12 Input shape: ValueError, reshape first
12 Input default: ValueError, reshape first
12 compute input: ValueError, reshape first
12 graph input: ValueError, reshape first
12 operand right: ValueError, reshape first
12 operand left: ValueError, reshape first
12 compound: ValueError, reshape first
12 class operand: ValueError, reshape first
12 Skein\Tensor: ValueError, reshape first
12 Parameter: ValueError, reshape first
12 Parameter assign: ValueError, reshape first
12 aggregate shape: ValueError, reshape first
12 aggregate tensor: ValueError, reshape first
12 computeInto: ValueError, reshape first
12 project computeInto: ValueError, reshape first
12 graph output: ValueError, reshape first
12 withInputs: ValueError, reshape first
12 chain start: ValueError, reshape first
12 tap: ValueError, reshape first
12 grad wrt: ValueError, reshape first
12 quantize_blocks: ValueError, reshape first
12 Quantized: ValueError, reshape first
12 copy_into: ValueError, reshape first
12 save: ValueError, reshape first
12 view (reshape): ValueError, reshape first
12 view (broadcast): ValueError, reshape first
12 dlpack import: ValueError, reshape first
12 eager: ValueError, reshape first
12 load npy: ValueError, reshape first
12 tensors_info npy: ValueError, reshape first
12 load safetensors: ValueError, reshape first
16 Input shape: ValueError, reshape first
16 Input default: ValueError, reshape first
16 compute input: ValueError, reshape first
16 graph input: ValueError, reshape first
16 operand right: ValueError, reshape first
16 operand left: ValueError, reshape first
16 compound: ValueError, reshape first
16 class operand: ValueError, reshape first
16 Skein\Tensor: ValueError, reshape first
16 Parameter: ValueError, reshape first
16 Parameter assign: ValueError, reshape first
16 aggregate shape: ValueError, reshape first
16 aggregate tensor: ValueError, reshape first
16 computeInto: ValueError, reshape first
16 project computeInto: ValueError, reshape first
16 graph output: ValueError, reshape first
16 withInputs: ValueError, reshape first
16 chain start: ValueError, reshape first
16 tap: ValueError, reshape first
16 grad wrt: ValueError, reshape first
16 quantize_blocks: ValueError, reshape first
16 Quantized: ValueError, reshape first
16 copy_into: ValueError, reshape first
16 save: ValueError, reshape first
16 view (reshape): ValueError, reshape first
16 view (broadcast): ValueError, reshape first
16 dlpack import: ValueError, reshape first
16 eager: ValueError, reshape first
16 load npy: ValueError, reshape first
16 tensors_info npy: ValueError, reshape first
16 load safetensors: ValueError, reshape first
