--TEST--
ggml-cuda (compiler 4): a measurement refused under load leaves the default as the process's answer for its key: a compile after the late timing takes the plan the first one took, and the late timing goes to the disk cache, for the next process. It went to memory too, and the plan changed within one process when the compile thread timed it: plan_same_twice.phpt's fingerprint changed from its third compile in the gate (the 3090 under the gate's load)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Attention, Graph, Input, MatMul, Project};
use function Skein\setup_async;
$f32 = fn(array $sh, float $z) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37 + $z), range(0, array_product($sh) - 1))))->view(DType::Float32, $sh);
[$hq, $hk, $d] = [8, 8, 16];   // (a head dimension ggml-cuda has no attention for: the backend's is its decomposition, the standard library's flashAttention measured well ahead)
$att = fn(int $t) => new Graph(['o' => new Attention(new Input('q', DType::Float32, [1, $hq, $t, $d]), new Input('k', DType::Float32, [1, $hk, $t, $d]), new Input('v', DType::Float32, [1, $hk, $t, $d]), causal: true)]);
/* the attention a compile took (attention_choices: the standard library's when it was measured faster). Each compile is of a new length in the
 * key's bucket (1024): its own plan, the key's answer */
$choice = function (int $t) use ($att, $f32, $hq, $hk, $d) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $g = $att($t);
    $p->compute($g, ['q' => $f32([1, $hq, $t, $d], 1.0), 'k' => $f32([1, $hk, $t, $d], 2.0), 'v' => $f32([1, $hk, $t, $d], 3.0)]);
    $as = "the backend's";
    foreach ($p->stats($g)['plans'] as $pl) foreach ($pl['attention_choices'] ?? [] as [$text]) if (preg_match("/the standard library's (\\w+) measured faster/", $text, $m)) $as = $m[1];
    return $as;
};
if (($argv[1] ?? '') === 'child') {
    $n = 2048;
    $x = new Input('x', DType::Float32, [$n, $n]);
    $y = $x; for ($i = 0; $i < 24; $i++) $y = new MatMul($y, $x);
    $long = new Graph(['y' => $y]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'async_min_ns' => 0]);
    $p->compute($long, ['x' => $f32([$n, $n], 0.0)]);
    setup_async(fn($s) => Fiber::suspend($s));
    $a = new Fiber(fn() => $p->compute($long, ['x' => $f32([$n, $n], 1.0)]));
    $s = $a->start();   // (a run live: the attention's measurement is refused, on this thread)
    $first = $choice(1024);
    while (!$a->isTerminated()) { if (is_resource($s)) { $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 10); } $s = $a->resume(); }
    for ($i = 0; $i < 100 && !glob(getenv('SKEIN_CACHE_DIR') . '/kernels/*.cost'); $i++) usleep(50000);   // (the compile thread times it, once quiet)
    echo json_encode(['first' => $first, 'after' => $choice(1000), 'disk' => count(glob(getenv('SKEIN_CACHE_DIR') . '/kernels/*.cost'))]), "\n";
    exit;
}
if (($argv[1] ?? '') === 'next') { echo json_encode(['next' => $choice(990)]), "\n"; exit; }
$args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$tmp = sys_get_temp_dir() . '/skein-pend-first-' . getmypid();
exec('rm -rf ' . escapeshellarg($tmp));
@mkdir($tmp, 0777, true);
$run = function (string $mode) use ($tmp, $php) {
    $out = [];
    exec('env -u SKEIN_KERNEL_NOCACHE -u SKEIN_TEST_ATTENTION_COST -u SKEIN_ATTENTION_MEASURE SKEIN_PROFILE=none SKEIN_TIMING=1 SKEIN_CACHE_DIR=' . escapeshellarg($tmp) . ' '
        . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . " $mode 2>&1", $out);
    return [json_decode((string)end($out), true) ?? [], implode("\n", $out)];
};
[$c, $text] = $run('child');
/* (compiler 4) the late timing's answer as kept on disk: the library's flashAttention where it leaves the backend's by more than the measurement
 * tells apart (graph.cpp leaves_default(): a twentieth and twice r); a lead within twice that is kept by the process only, and the next one
 * measures again (thin_lead()) */
$late = null;
foreach (glob("$tmp/kernels/*.cost") ?: [] as $f) if (preg_match('/^([\d.]+) ([\d.]+) [\d.]+ \d+ \d+(?: r ([\d.]+))?\n/', (string)file_get_contents($f), $m)) {
    [$t0, $t1, $r] = [(float)$m[1], (float)$m[2], isset($m[3]) ? (float)$m[3] : -1.0];
    $late = $t0 - $t1 > max(0.05 * $t1, 2 * $r) ? 'flashAttention' : "the backend's";
}
[$n, $ntext] = $run('next');
exec('rm -rf ' . escapeshellarg($tmp));
$queued = str_contains($text, 'attention on ggml-cuda:0 not timed while other runs run');
echo $queued ? "refused under load\n" : 'not refused: ' . substr($text, -300) . "\n";
echo ($c['first'] ?? null) === "the backend's" && ($c['after'] ?? null) === "the backend's" ? "the compile after the late timing took the first answer, the default\n" : 'another answer: ' . json_encode($c) . "\n";
echo ($c['disk'] ?? 0) >= 1 ? "the late timing on disk\n" : "no timing on disk\n";
$measured = str_contains($ntext, 'attention on ggml-cuda:0 timed') || preg_match('/^attention: .* measured in /m', $ntext);
$ok = $late !== null ? ($n['next'] ?? null) === $late && !$measured : $measured;   /* (an answer on disk: taken, nothing measured; none, a thin lead: measured again) */
echo $ok ? "the next process followed the disk: the answer kept there, or measured again where the lead was thin\n" : 'the next process: ' . json_encode($n) . ($measured ? ', measured' : '') . ', on disk: ' . json_encode($late) . "\n";
if (getenv('SHOW')) echo json_encode($c + $n), "\n";
?>
--EXPECT--
refused under load
the compile after the late timing took the first answer, the default
the late timing on disk
the next process followed the disk: the answer kept there, or measured again where the lead was thin
