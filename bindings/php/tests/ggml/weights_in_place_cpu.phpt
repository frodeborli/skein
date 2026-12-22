--TEST--
ggml: (archs round 8) on ggml-cpu a weight from a mapped file is read where it is, not copied: the anonymous memory a compile and run adds stays
far below the weights' size, and below the placement's estimate of the stage (weights + state + activations), the bound the host-memory rule plans
with. gpt-oss-120b's ggml-cpu stage (39.75 GB of weights) held them twice, the file's pages and an anonymous copy, and the process was killed at its
40 GB limit while the stages were made; gpt-oss-20b with 5.9 GB on ggml-cpu peaked at 8.3 GB anonymous, 1.7 GB read in place. A weight in a
caller's buffer (not a mapped file) is still copied: the caller may write to it
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
if (!is_readable('/proc/self/status') || !preg_grep('/^RssAnon/', file('/proc/self/status'))) die('skip needs /proc/self/status (RssAnon)'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute};
$anon = fn() => (int)preg_replace('/\D/', '', current(preg_grep('/^RssAnon/', file('/proc/self/status')))) * 1024;
$K = 4096; $N = 4096;   // 64 MB of Float32
$f = tempnam(sys_get_temp_dir(), 'skein-wmap-');
register_shutdown_function(fn() => @unlink($f));
$h = fopen($f, 'w');
for ($r = 0; $r < $N; $r++) fwrite($h, pack('g*', ...array_fill(0, $K, ($r % 7) * 0.001)));
fclose($h);
$xv = Buffer::fromString(pack('g*', ...array_fill(0, $K, 1.0)))->view(DType::Float32, [1, $K]);
foreach (['a mapped file' => Buffer::fromFile($f), "a caller's buffer" => Buffer::fromString(file_get_contents($f))] as $what => $buf) {
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $K]), new Permute($buf->view(DType::Float32, [$N, $K]), [1, 0]))]);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $st = $p->placement($g, ['x' => $xv])['stages'][0];
    $a0 = $anon();
    [$y] = array_values($p->compute($g, ['x' => $xv]));
    $grew = $anon() - $a0;
    // (compiler round 8, decision 45) the stage's figure is the plan's own now (its weights and what its allocator lays its values out in),
    // not a walk with margins: what the process holds besides the stage (the plan's own structures, the result as a PHP array, the
    // allocator's pages: 24 KB over the old margin-free sum here) is allowed 1 MB
    $est = $st['weights'] + $st['state'] + $st['activations'] + (1 << 20);
    printf("%s: %.3f; anonymous memory %s; within the estimate: %s\n", $what, $y[0][6], $grew < $N * $K * 4 / 4 ? 'less than a quarter of the weights' : 'at least a quarter of the weights (a copy)', $grew <= $est ? 'yes' : sprintf('no (%d > %d)', $grew, $est));
    unset($p, $g, $y);
}
?>
--EXPECT--
a mapped file: 24.576; anonymous memory less than a quarter of the weights; within the estimate: yes
a caller's buffer: 24.576; anonymous memory at least a quarter of the weights (a copy); within the estimate: yes
