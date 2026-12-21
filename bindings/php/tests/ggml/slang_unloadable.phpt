--TEST--
Slang that does not load (SKEIN_SLANG_LIB names a missing file: an override, not replaced by the bundled copy): the graph runs as ggml's own operations, as the reference, and explain() says generated kernels are off and why
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_KERNEL_NOCACHE=1
SKEIN_SLANG_LIB=/nonexistent/libslang-compiler.so
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, Tanh, RmsNorm, Softmax};
$H = 384; $T = 5;
$v = fn(float $s) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.731 + $s), range(0, $T * $H - 1))))->view(DType::Float32, [1, $T, $H]);
$x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
$w = Buffer::fromString(pack('g*', ...array_fill(0, $H, 1.0)))->view(DType::Float32, [$H]);
$sum = new Add(new Tanh($x), $r);
$n = new RmsNorm($sum, $w, 1e-6);   // (the residual add, norm and softmax of fusion_generated.phpt: formed as kernels)
$g = new Graph(['n' => $n, 'next' => new Add($sum, new Mul($n, 0.5)), 'sm' => new Softmax($sum, -1)]);
$in = ['x' => $v(1.0), 'r' => $v(2.0)];
$ref = (new Project(backend: 'reference'))->compute($g, $in);
foreach (Skein\backends()['ggml'] as $d) {
    if (!str_starts_with($d, 'ggml-cuda')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $out = $p->compute($g, $in);
    $gen = 0; foreach ($p->stats($g)['plans'] as $pl) $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0);
    $m = 0.0;
    foreach ($ref as $k => $t) {
        $a = unpack('g*', $out[$k]->to(CpuDevice::get())->buffer->toString()); $q = unpack('g*', $t->buffer->toString());
        foreach ($a as $i => $val) $m = max($m, abs($val - $q[$i]) / max(1.0, abs($q[$i])));
    }
    $e = $p->explain($g);
    echo "as the reference: ", $m < 2e-5 ? 'yes' : "no ($m)", "\n";
    echo "generated kernels ran: ", $gen, "\n";
    echo preg_match("/Generated kernels: off.*SKEIN_SLANG_LIB.*\/nonexistent\/libslang-compiler.so/", $e) ? "explain: off, says why\n" : "explain does not say why:\n$e\n";
    break;
}
?>
--EXPECT--
as the reference: yes
generated kernels ran: 0
explain: off, says why
