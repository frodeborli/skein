--TEST--
ggml (widen round 9): rms_norm_grad, softmax_grad, silu_grad and rope_grad of BFloat16 and Float16 operands run as ggml's backward kernels
(require_kernels: the operands widened, the kernel in Float32, the results rounded once to their dtypes), within the reference's
decomposition, which rounds every step. Before, they were claimed for Float32 only: SmolLM2's BFloat16 training step ran its 30 layers'
silu_grad, rope_grad and rms_norm_grad as decompositions (1,002 multiplies, 183 row sums, 183 divisions of a step). (Compiler 4: at
precision 'high', autocast's region off: at 'medium' the backward pass runs the norms and softmax in Float32, as torch's autocast does, and
the operands these kernels meet are no longer BFloat16)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? []) || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Graph, Input, Project};
use Skein\{Cast, Mul, RmsNorm, Rope, Silu, Softmax, Sum};
mt_srand(5);
$f = fn($s, $sc = 1.0, $o = 0.0) => (new Cast(gfd_rand($s, $sc, $o), DType::Float32))->compute();
$v = ['x' => $f([1, 4, 6, 64]), 'w' => $f([64]), 'r' => $f([1, 4, 6, 64])];
foreach ([DType::BFloat16, DType::Float16] as $dt) {
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $x = new Cast($i['x'], $dt); $w = new Cast($i['w'], $dt);
    $h = new RmsNorm($x, $w);
    $h = new Rope($h, gfd_ints([6], [0, 1, 2, 3, 4, 5]), 10000.0);
    $y = new Mul(new Silu($h), new Softmax($h));
    $loss = new Sum(new Cast(new Mul($y, new Cast($i['r'], $dt)), DType::Float32));
    $g = new Graph(['loss' => $loss] + Skein\grad($loss, ['x' => $i['x'], 'w' => $i['w']]));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    $lines = [];
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-cuda') && !str_starts_with($d, 'ggml-cpu')) continue;
        $name = preg_replace('/:\d+$/', '', $d);
        try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true], matmulPrecision: 'high'))->compute($g, $v)); }
        catch (Throwable $e) { $lines[$name] = "$name: " . substr($e->getMessage(), 0, 160); continue; }
        $bad = [];
        foreach ($want as $k => $wv) {
            $sc = max(1e-30, max(array_map('abs', $wv))); $diff = 0.0;
            foreach ($wv as $e => $z) $diff = max($diff, abs($z - $got[$k][$e]));
            if ($diff > ($dt === DType::BFloat16 ? 4e-2 : 1e-2) * $sc)   /* (Float16 1e-2 since compiler round 2: the reference's silu computes in Float32 and rounds once; ggml keeps its intermediates wider than Float16 too, 6.5e-3 apart) */ $bad[] = sprintf('%s %.2g', $k, $diff / $sc);
        }
        $lines[$name] = $name . ': ' . ($bad ? implode(', ', $bad) : 'kernels, within the reference');
    }
    ksort($lines);
    echo $dt->name, "\n  ", implode("\n  ", array_unique($lines)), "\n";
}
?>
--EXPECT--
BFloat16
  ggml-cpu: kernels, within the reference
  ggml-cuda: kernels, within the reference
Float16
  ggml-cpu: kernels, within the reference
  ggml-cuda: kernels, within the reference
