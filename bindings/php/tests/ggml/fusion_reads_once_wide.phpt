--TEST--
ggml-cuda (compiler 4): a generated kernel of a warp a row reads a row of up to 1024 once (a residual add, its bias and a layer norm of 768,
24 elements a thread: the operands in registers before the reductions, not read again by each of its four loops), values as the reference's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE_MEMORY_RULE=0
SKEIN_FUSE=1
SKEIN_KERNEL_NOCACHE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Tanh, LayerNorm};
if (($argv[1] ?? '') !== 'child') {   // the kernels' sources are written to stderr (SKEIN_KERNEL_DEBUG): read from a child
    $args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
    $php = [];
    for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
    $out = (string)shell_exec('SKEIN_KERNEL_DEBUG=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1');
    echo str_contains($out, 'as the reference') ? "as the reference\n" : $out;
    $warp = $once = 0;
    foreach (array_slice(explode('---- generated kernel', $out), 1) as $k) {
        if (!str_contains($k, 'e_ < 768') && !str_contains($k, 'it < 24')) continue;
        $warp++;
        $once += (int)(preg_match('/^\s*r\d+\[it\] = LD_/m', $k) && !preg_match('/^\s*for \(int e_ = lane; e_ < 768/m', $k));
    }
    echo "kernels over rows of 768: $warp, reading their rows once: $once\n";
    exit;
}
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$D = 768; $T = 1024;
$x = new Input('x', DType::Float32, [$T, $D]); $r = new Input('r', DType::Float32, [$T, $D]);
$h = new Add($x, new Add(new Tanh($r), $T32($F($D, 4.0), [$D])));
$g = new Graph(['h' => $h, 'n' => new LayerNorm($h, $T32($F($D, 5.0), [$D]), $T32($F($D, 6.0), [$D]), 1e-5)]);
$in = ['x' => $T32($F($T * $D, 1.0), [$T, $D]), 'r' => $T32($F($T * $D, 2.0), [$T, $D])];
$ref = (new Project(backend: 'reference'))->compute($g, $in);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$out = $p->compute($g, $in);
$bad = [];
foreach ($ref as $k => $t) {
    $a = unpack('g*', $out[$k]->to(CpuDevice::get())->buffer->toString()); $q = unpack('g*', $t->buffer->toString()); $m = 0.0;
    foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
    if (count($a) !== count($q) || !($m <= 2e-5)) $bad[] = "$k: $m from the reference";
}
echo $bad ? implode("\n", $bad) : 'as the reference', "\n";
?>
--EXPECT--
as the reference
kernels over rows of 768: 1, reading their rows once: 1
