--TEST--
ggml (ternary round 4): Tanh is Float32's tanh on every ggml device, within 2^-21 of tanh (libm's tanhf and CUDA's are within 2 ulp), and the tanh form of Gelu within 2^-20 of (|y| + |x|). ggml-cuda is built with -use_fast_math, under which CUDA 13's nvcc makes tanhf the tanh.approx.f32 instruction (2^-11 relative error): on black's RTX PRO 6000 tanh(1) was 0.76160097 (6.8e-6 off) and a residual add of a tanh read by an RMS norm left add_rms_norm.phpt's bound. ggml-vulkan's tanh (the 3090's) cancels for small |x| (0 at 1e-30, 15 ulp at 0.1). The plugin measures ggml's tanh per device (tanh_exact()) and where it is not Float32's computes Tanh with its own kernel (ggml-cuda) or tanh's odd series below |x| = 0.3 (elsewhere) (backend_info "tanh": "own"; option exact_tanh=off: ggml's)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Tanh, Gelu};
$v = [0.0, 1e-30, -1e-7, 1e-4, -3e-3];
for ($i = 0; $i < 400; $i++) $v[] = round(($i - 200) * 0.0613 + sin($i) * 0.01, 6);
$v = array_values(unpack('g*', pack('g*', ...$v)));   // (the Float32 values)
$n = count($v);
$x = new Input('x', DType::Float32, [$n]);
$g = new Graph(['t' => new Tanh($x), 'g' => new Gelu($x, true)]);
$in = ['x' => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$n])];
$out = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    [$t, $gl] = array_map(fn($r) => array_values(unpack('g*', $r->to(CpuDevice::get())->buffer->toString())), $p->compute($g, $in));
    $et = $eg = 0.0;
    foreach ($v as $i => $xv) {
        $w = tanh($xv);
        $et = max($et, abs($t[$i] - $w) / max(abs($w), 1e-300));
        $wg = 0.5 * $xv * (1 + tanh(0.7978845608028654 * ($xv + 0.044715 * $xv ** 3)));
        $eg = max($eg, abs($gl[$i] - $wg) / (abs($wg) + abs($xv) + 1e-300));
    }
    $out[] = $et <= 2 ** -21 && $eg <= 2 ** -20 ? null : sprintf('%s: tanh %.3g, gelu %.3g of the bound', $d, $et / 2 ** -21, $eg / 2 ** -20);
}
echo implode("\n", array_filter($out)) ?: 'every device: Float32\'s tanh, the tanh form of gelu within its bound', "\n";
?>
--EXPECT--
every device: Float32's tanh, the tanh form of gelu within its bound
