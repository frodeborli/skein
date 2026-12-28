--TEST--
ggml-cuda (compiler 4): a training step with gradient clipping (AdamW, clipNorm) updates each parameter by the plugin's AdamW kernel reading the gradient times the clip's coefficient (adamw_scaled, one per parameter; as torch's fused AdamW takes the clip's scale), not a product over each gradient first; and a Linear's weight gradient is made in the weight's own layout (no transposing copies before the update). The parameters after three steps are the reference backend's, clipped and not (max_norm below and above the gradients' norm), within 1e-4 of the largest: Float32 throughout, in another order than the reference's (3 steps: 1.3e-5 measured on black). SKEIN_FUSE=0: the product of the coefficient a node of its own, not a generated kernel's
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--ENV--
SKEIN_FUSE=0
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Mean, Project, Tanh, Transpose};
use Skein\train\AdamW;
$f32 = fn(array $sh, float $z, float $s = 1.0) => Buffer::fromString(pack('g*', ...array_map(fn($i) => $s * sin($i * 0.37 + $z), range(0, array_product($sh) - 1))))->view(DType::Float32, $sh);
$host = fn($t) => array_values(unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString()));
[$R, $I, $H, $O] = [64, 32, 48, 16];
foreach ([[0.05, 'clipped'], [1e3, 'not clipped']] as [$max, $what]) {
    $res = [];
    foreach (['reference' => new Project(backend: 'reference'), 'ggml-cuda' => new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'highest')] as $be => $pr) {
        $vals = ['w1' => $f32([$H, $I], 0.1, 0.2), 'b1' => $f32([$H], 0.2, 0.1), 'w2' => $f32([$O, $H], 0.3, 0.2)];
        $p = []; foreach ($vals as $k => $t) $p[$k] = new Input($k, DType::Float32, $t->shape->toArray());
        $x = new Input('x', DType::Float32, [$R, $I]); $y = new Input('y', DType::Float32, [$R, $O]);
        $h = new Tanh(new MatMul($x, new Transpose($p['w1'], 0, 1)) + $p['b1']);
        $d = new MatMul($h, new Transpose($p['w2'], 0, 1)) - $y;
        $opt = new AdamW(1e-2, weightDecay: 1e-2, clipNorm: $max);
        $opt->project = $pr;
        $st = $opt->state($vals);
        $g = $opt->graph(new Mean($d * $d), $p);
        for ($k = 1; $k <= 3; $k++) $opt->step($g, $vals, $st, $k, ['x' => $f32([$R, $I], 0.5 + $k), 'y' => $f32([$R, $O], 0.7 + $k)]);
        $res[$be] = array_merge(...array_map($host, array_values($vals)));
        if ($be === 'ggml-cuda') { $scaled = 0; $plan = $pr->plan($g); array_walk_recursive($plan, function ($v, $k) use (&$scaled) { if ($k === 'adamw_scaled') $scaled += $v; }); }
    }
    $sc = max(array_map('abs', $res['reference'])); $dd = 0.0;
    foreach ($res['reference'] as $e => $v) $dd = max($dd, abs($v - $res['ggml-cuda'][$e]));
    echo "$what: ", $dd <= 1e-4 * $sc ? 'the reference backend\'s parameters' : sprintf('%.3g of the largest from the reference', $dd / $sc), ", adamw_scaled $scaled\n";
}
?>
--EXPECT--
clipped: the reference backend's parameters, adamw_scaled 3
not clipped: the reference backend's parameters, adamw_scaled 3
