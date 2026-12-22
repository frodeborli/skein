--TEST--
ggml: a generated kernel does not read an operand of a concatenation or a padding outside its branch (compiler round 5: the reads moved to the kernel's start were made for every element, at positions outside the operand where the branch is not taken: an illegal memory access in a diffusion pipeline, once in several runs)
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
use Skein\{Graph, Input, Project, Tanh, Clamp, Concat, Pad};
if (($argv[1] ?? '') !== 'child') {   // the kernels' sources are written to stderr (SKEIN_KERNEL_DEBUG): read from a child
    $args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
    $php = [];
    for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
    $out = (string)shell_exec('SKEIN_KERNEL_DEBUG=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1');
    $kernels = substr_count($out, '---- generated kernel');
    $branches = preg_match_all('/^\s*(else )?(if \(.*\) )?\{\s*$/m', $out);
    $early = preg_match_all('/^\s*r\d+(\[it\])? = LD_/m', $out);   // a read at the kernel's start
    echo str_contains($out, 'as the reference') ? "as the reference\n" : $out;
    echo $kernels >= 2 && $branches >= 3 ? "kernels with branches ran\n" : "$kernels kernels, $branches branches\n";
    echo $early ? "$early reads of a branch's operand at the kernel's start\n" : "no operand of a branch is read outside it\n";
    exit;
}
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$a = new Input('a', DType::Float32, ['seq', 96]); $b = new Input('b', DType::Float32, ['seq', 160]);
$bad = [];
foreach (['concat' => new Tanh(new Clamp(new Concat([$a, $b], 1), -1.2, 1.2)) * 2.0, 'pad' => new Tanh(new Clamp(new Pad($a, [[0, 0], [40, 24]], 0.5), -1.2, 1.2)) * 2.0] as $name => $o) foreach ([1, 7] as $T) {
    $g = new Graph([$name => $o]);
    $in = array_intersect_key(['a' => $T32($F($T * 96, 1.0), [$T, 96]), 'b' => $T32($F($T * 160, 2.0), [$T, 160])], $name === 'pad' ? ['a' => 1] : ['a' => 1, 'b' => 1]);
    $ref = (new Project(backend: 'reference'))->compute($g, $in);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $out = $p->compute($g, $in);
    $gen = 0;
    foreach ($p->stats($g)['plans'] as $pl) $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0);
    if (!$gen) $bad[] = "T=$T $name: no generated kernel ran";
    $x = unpack("g*", array_values($out)[0]->to(CpuDevice::get())->buffer->toString()); $q = unpack("g*", array_values($ref)[0]->buffer->toString()); $m = 0.0;
    foreach ($x as $i => $v) $m = max($m, abs($v - $q[$i]));
    if (count($x) !== count($q) || !($m <= 2e-5)) $bad[] = "T=$T $name: $m from the reference";
}
echo $bad ? implode("\n", $bad) : 'as the reference', "\n";
?>
--EXPECT--
as the reference
kernels with branches ran
no operand of a branch is read outside it
