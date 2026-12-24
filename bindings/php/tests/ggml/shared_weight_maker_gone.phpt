--TEST--
ggml (compiler round 19): weight memory outlives the plan that made it while another plan reads it; the tensors only the maker read are then nobody's. Their captured tensors were read again after they were freed (reside('drop'), then a run: a crash), and a new tensor mapped at a freed one's address was given the freed one's values (the weight cache finds a weight by its tensor's address)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml backend'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Project, MatMul, Add, Input};
$n = 2048;   // 16 MB a weight, each a mapped file: unmapped when its tensor goes
$paths = [];
$file = function (float $v) use ($n, &$paths) {
    @mkdir($dir = __DIR__ . '/shared_weight_maker_gone.tmp');   // (removed by the CLEAN section, also after a crash)
    $paths[] = $path = "$dir/w$v.bin";
    file_put_contents($path, str_repeat(pack('g', $v), $n * $n));
    return Buffer::fromFile($path)->view(DType::Float32, [$n, $n]);
};
$x = Buffer::fromString(str_repeat(pack('g', 1.0), $n))->view(DType::Float32, [$n]);
$xi = new Input('x', DType::Float32, [$n]);
$y = fn(Project $p, Graph $g) => round(array_values($p->compute($g, ['x' => $x]))[0][0] / $n, 3);   // (the sum of the weights' values)
foreach (Skein\backends()['ggml'] as $dev) {
    if (!preg_match('/^ggml-(cpu|cuda|vulkan):0$/', $dev)) continue;
    $p = new Project(["ggml:$dev"]);
    $w1 = $file(1.0); $w2 = $file(2.0);
    $g1 = new Graph(['y' => new Add(new MatMul($w1, $xi), new MatMul($w2, $xi))]);   // makes the memory of both weights
    $g2 = new Graph(['y' => new MatMul($w1, $xi)]);                                    // reads w1 there
    $p->add($g1, name: 'maker');
    $a = $y($p, $g1); $b = $y($p, $g2);
    $ok = $a == 3.0 && $b == 1.0;
    unset($g1);   // a named model gone: its plan goes, the memory stays for g2
    unset($w2);   // the tensor only the maker read: unmapped
    $p->reside($g2, 'drop');
    $kept = array_values($p->memory($g2))[0]['kept_in_host'];
    $b = $y($p, $g2);
    $ok = $ok && $b == 1.0;
    $w3 = $file(3.0);   // (mapped where w2 was, when the system gives the address back)
    $g3 = new Graph(['y' => new MatMul($w3, $xi)]);
    $got = $y($p, $g3);
    $p->reside($g2, 'drop');
    $b = $y($p, $g2); $c = $y($p, $g3);
    $ok = $ok && $b == 1.0 && $c == 3.0;
    if (!$ok || $kept !== 0 || $got != 3.0) { $bad = true; printf("%s: %s, dropped weights kept in host memory: %s bytes, a new tensor's product %g (want 3)\n", $dev, $ok ? 'right' : 'WRONG', json_encode($kept), $got); }
    unset($p, $g2, $g3, $w1, $w3);
}
foreach ($paths as $path) @unlink($path);
@rmdir(__DIR__ . '/shared_weight_maker_gone.tmp');
if (empty($bad)) echo "ok\n";
?>
--CLEAN--
<?php
$dir = __DIR__ . '/shared_weight_maker_gone.tmp';
foreach (glob("$dir/*.bin") ?: [] as $f) @unlink($f);
@rmdir($dir);
?>
--EXPECT--
ok
