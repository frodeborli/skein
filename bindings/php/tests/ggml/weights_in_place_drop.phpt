--TEST--
ggml: (archs round 9) weights ggml-cpu reads in place from a mapped file are the plan's weights: memory() counts them as a weight buffer that
is read again from its file, and moving them off (reside 'drop', what a project does to make room) gives the mapping's pages back; the next run
reads them from the file again and gives the same result. Since round 8 such weights were no buffer of the plan: a project under a budget had
nothing it could move off ggml-cpu (skein-std ProjectTest: eviction on every ggml device), and 'drop' left them in memory
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
if (!is_readable('/proc/self/smaps')) die('skip needs /proc/self/smaps'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute};
$K = 4096; $N = 4096;   // 64 MB of Float32
$f = tempnam(sys_get_temp_dir(), 'skein-wdrop-');
register_shutdown_function(fn() => @unlink($f));
$h = fopen($f, 'w');
for ($r = 0; $r < $N; $r++) fwrite($h, pack('g*', ...array_fill(0, $K, ($r % 7) * 0.001)));
fflush($h); fsync($h); fclose($h);   // (clean pages: a page out drops them at once)
$rss = function () use ($f) {   // the bytes of the file's mapping in this process's memory
    $n = 0; $in = false;
    foreach (file('/proc/self/smaps') as $l) {
        if (preg_match('/^[0-9a-f]+-[0-9a-f]+ /', $l)) $in = str_ends_with(rtrim($l), $f);
        elseif ($in && preg_match('/^Rss:\s+(\d+) kB/', $l, $m)) $n += (int)$m[1] * 1024;
    }
    return $n;
};
$W = $N * $K * 4;
$xv = Buffer::fromString(pack('g*', ...array_fill(0, $K, 1.0)))->view(DType::Float32, [1, $K]);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $K]), new Permute(Buffer::fromFile($f)->view(DType::Float32, [$N, $K]), [1, 0]))]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
[$y] = array_values($p->compute($g, ['x' => $xv]));
$m = $p->memory($g)['ggml:ggml-cpu:0'];
printf("ran: %.3f; weights counted: %s; mapped pages in memory: %s\n", $y[0][6], $m['weights'] >= $W ? 'yes' : "no ({$m['weights']})", $rss() >= $W / 2 ? 'most' : 'few');
$p->reside($g, 'drop');
$m = $p->memory($g)['ggml:ggml-cpu:0'];
printf("dropped: resident %s, kept in host memory %d; mapped pages in memory: %s\n", var_export($m['resident'], true), $m['kept_in_host'], $rss() < $W / 4 ? 'few' : sprintf('most (%.1f MB)', $rss() / 1e6));
[$y] = array_values($p->compute($g, ['x' => $xv]));
printf("ran again: %.3f; resident %s; mapped pages in memory: %s\n", $y[0][6], var_export($p->memory($g)['ggml:ggml-cpu:0']['resident'], true), $rss() >= $W / 2 ? 'most' : 'few');
?>
--EXPECT--
ran: 24.576; weights counted: yes; mapped pages in memory: most
dropped: resident false, kept in host memory 0; mapped pages in memory: few
ran again: 24.576; resident true; mapped pages in memory: most
