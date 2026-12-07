--TEST--
placement (widen round 10): the checkpointed BFloat16 loop of estimate_checkpoint_recompute under prefer 'accuracy' (fused kernels off: its
silu_grad of BFloat16 operands decomposed) holds no more than estimated, and not more than twice less. Estimated 61.9 MB, it held 268.6 MB
(ggml-cpu and ggml-cuda alike; SmolLM2-135M's checkpointed step at 4096 tokens 1.13 times its estimate): the steps that read a decomposition
are made after every other step, so every layer's recomputation runs before the first gradient, and the plugin keeps a widened Float32 copy of
each BFloat16 operand of a step it computes in Float32, and makes permuted operands of 16-bit products contiguous
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Cast, Graph, Input, MatMul, Project, Reshape, Scan, Silu, Sin, Sum};
[$T, $H, $F, $L] = [2048, 64, 512, 16];
$det = fn($n, $s, $f) => (new Reshape(new Sin(new Arange(0, $n, 1, DType::Float32) * $f), $s))->compute();
$v = ['x' => $det($T * $H, [$T, $H], 0.37), 'w1' => $det($L * $H * $F, [$L, $H, $F], 0.011), 'w2' => $det($L * $H * $F, [$L, $H, $F], 0.013), 'w3' => $det($L * $F * $H, [$L, $F, $H], 0.017)];
$in = []; foreach ($v as $k => $t) $in[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$bf = fn($e) => new Cast($e, DType::BFloat16);
$sc = new Scan(function (array $c, callable $row) use ($in, $bf) {   // a SwiGLU layer in BFloat16 (the products: the plugin's own nodes on ggml-cuda)
    $u = new MatMul($c['x'], $bf($row($in['w1'])));
    $g = new MatMul($c['x'], $bf($row($in['w2'])));
    return [['x' => $c['x'] + new MatMul(new Silu($u) * $g, $bf($row($in['w3'])))], []];
}, ['x' => $bf($in['x'])], $L, checkpoint: true);
$y = new Cast($sc->carries['x'], DType::Float32);
$g = new Graph(Skein\grad(new Sum($y * $y), ['dx' => $in['x'], 'dw1' => $in['w1'], 'dw2' => $in['w2'], 'dw3' => $in['w3']]));
$p = new Project(backend: 'auto', options: ['devices' => [getenv('DEV') ?: 'ggml:ggml-cpu:0']], prefer: 'accuracy');   // (ggml-cpu: the same values as on ggml-cuda, and no GPU)
$p->compute($g, $v);
$pl = $p->placement($g, $v);
$est = 0; foreach ($pl['stages'] as $st) $est += $st['weights'] + $st['state'] + $st['activations'];
$held = 0; foreach ($pl['ran'] as $k => $r) $held += $r['backend_bytes'] + $pl['stages'][$k]['state'];   // (as runs/r67/memory.php counts it)
if (getenv('SHOW')) printf("estimated %.1f MB, held %.1f MB\n", $est / 1e6, $held / 1e6);
echo $est >= $held ? "not below what is held\n" : sprintf("estimated %.1f MB, below the %.1f MB held\n", $est / 1e6, $held / 1e6);
echo $est <= 2 * $held ? "within twice it\n" : sprintf("estimated %.1f MB, %.1f times the %.1f MB held\n", $est / 1e6, $est / $held, $held / 1e6);
?>
--EXPECT--
not below what is held
within twice it
