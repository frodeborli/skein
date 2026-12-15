--TEST--
placement (widen round 8): the estimate's margin for weight-sized values (five times the largest: a gradient, an optimizer's new state)
counts values of the element count of the training state the graph gives back, and of a weight's only in as many dimensions (other than 1).
Before, any value of a weight's element count: a LoRA step's logits [B, T, vocab] when B T is the hidden size (the frozen embedding's count),
and Llama 3.2 1B's step (B 4, T 512) was estimated at 13.5 GB of activations against about 7 GB held. This small one was estimated at 3.2
times what the plugin held; now within twice, and not below it (since the memory round the guess is replaced by the backend's own figure once the stage has run)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Arange, Cast, CrossEntropy, Graph, Input, MatMul, Permute, Project, Reshape, Sin, Take};
[$V, $H, $R] = [32000, 256, 8];
$det = fn($n, $s, $f, $t = DType::Float32) => (new Cast(new Reshape(new Sin(new Arange(0, $n, 1, DType::Float32) * $f), $s), $t))->compute();
$E = $det($V * $H, [$V, $H], 0.37, DType::BFloat16);   // the frozen embedding in BFloat16, tied to the head (as Llama 3.2's)
$tok = new Input('tokens', DType::Int64, [2, $H / 2]);   // B T = the hidden size
$a = new Input('a', DType::Float32, [$R, $H]); $b = new Input('b', DType::Float32, [$H, $R]);
$x = new Cast(new Take($E, $tok), DType::Float32);
$y = $x + new MatMul(new MatMul($x, new Permute($a, [1, 0])), new Permute($b, [1, 0]));
$logits = new Cast(new MatMul(new Cast($y, DType::BFloat16), new Permute($E, [1, 0])), DType::Float32);   // [B, T, vocab] in Float32: the embedding's element count, twice its bytes
$g = new Graph(Skein\grad(new CrossEntropy($logits, new Input('targets', DType::Int64, [2, $H / 2])), ['da' => $a, 'db' => $b]));
$ids = Tensor::fromArray(array_chunk(array_map(fn($i) => ($i * 7919) % $V, range(0, $H - 1)), $H / 2), DType::Int64);
$v = ['tokens' => $ids, 'targets' => Tensor::fromArray(array_chunk(array_map(fn($i) => ($i * 31 + 5) % $V, range(0, $H - 1)), $H / 2), DType::Int64),
    'a' => $det($R * $H, [$R, $H], 0.11), 'b' => $det($H * $R, [$H, $R], 0.05)];
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
$p->compute($g, $v);
$pl = $p->placement($g, $v);
$est = 0; foreach ($pl['stages'] as $st) $est += $st['activations'];
$held = 0; foreach ($pl['ran'] as $r) $held += $r['backend_bytes'] - $r['weights_uploaded'] - $r['weights_shared'];   // (what the backend holds besides the weights: after the run, the activations are what it measured)
$logitsBytes = 4 * $H * $V;
if (getenv("SHOW")) printf("activations estimated %.1f MB, held %.1f MB, logits %.1f MB\n", $est / 1e6, $held / 1e6, $logitsBytes / 1e6);
echo $est <= 2 * $held ? "within twice what is held\n" : sprintf("estimated %.1f MB, %.1f times the %.1f MB held\n", $est / 1e6, $est / $held, $held / 1e6);
echo $held > 0 && $est >= $held ? "not below it\n" : sprintf("estimated %.1f MB, below the %.1f MB held\n", $est / 1e6, $held / 1e6);
?>
--EXPECT--
within twice what is held
not below it
