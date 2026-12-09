--TEST--
ggml: (archs round 10) weights ggml-cpu reads in place from a mapped file are read into memory by a thread of their own once the plan's first run is done (MADV_POPULATE_READ, chunked: neither compile nor the first run waits for the disk), when they fit
what the process may still take: a later run that reads weights no run read before (a mixture's other experts) finds them in memory. Each
page came in by a major fault on its first use: gpt-oss-20b on ggml-cpu, 61,819 of them, decode steps from 0.11 to 1.09 s as the router
picked experts not read yet. With no room for them (SKEIN_TEST_HOST_LEFT) they are not read ahead, and backend_info says which
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
if (PHP_OS_FAMILY !== 'Linux' || !function_exists('getrusage') || trim((string)shell_exec('dd --version 2>/dev/null | head -1')) === '') die('skip needs Linux and GNU dd (iflag=nocache)'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute, Project, Quantized, Take};
$E = 16; $N = 1024; $K = 2048;   // 16 experts of 2.1 MB, Q8_0 (a mixture's experts: ggml's indexed product reads the chosen ones where they are)
$f = tempnam(sys_get_temp_dir(), 'skein-ahead-');
register_shutdown_function(fn() => @unlink($f));
foreach (['room' => null, 'no room' => '1000000'] as $label => $left) {
    $h = fopen($f, 'w');
    $blk = pack('v', 0x2000) . str_repeat("\x03", 32);
    for ($r = 0; $r < $E * $N; $r++) fwrite($h, str_repeat($blk, $K / 32));
    fflush($h); fsync($h); fclose($h);
    shell_exec('dd if=' . escapeshellarg($f) . ' iflag=nocache count=0 status=none');   // (the file's pages out of the page cache: its first reads are from the disk)
    if ($left) putenv("SKEIN_TEST_HOST_LEFT=$left");
    $W = new Quantized(Buffer::fromFile($f)->view(DType::UInt8, [$E * $N * $K / 32 * 34]), 'q8_0', [$E, $N, $K]);
    $ids = new Input('ids', DType::Int64, [2]);
    $a = new Cast(new Cast(new Input('x', DType::Float32, [2, 1, $K]), 'q8_1'), DType::Float32);
    $g = new Graph(['y' => new MatMul($a, new Permute(new Cast(new Take($W, $ids, 0), DType::Float32), [0, 2, 1]))]);
    $x = Buffer::fromString(pack('g*', ...array_fill(0, 2 * $K, 1.0)))->view(DType::Float32, [2, 1, $K]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    $p->compute($g, ['x' => $x, 'ids' => Buffer::fromString(pack('q*', 0, 0))->view(DType::Int64, [2])]);   // (made, and run on expert 0)
    if ($left) putenv('SKEIN_TEST_HOST_LEFT');
    for ($i = 0; $i < 200 && in_array($p->stats($g)['plans'][0]['backend_info']['weights_prefetch'] ?? '', ['reading ahead', 'read ahead after the first run'], true); $i++) usleep(50000);   // (the read-ahead runs on a thread of its own)
    $m0 = getrusage()['ru_majflt'];
    for ($e = 1; $e < $E; $e += 2) $p->compute($g, ['x' => $x, 'ids' => Buffer::fromString(pack('q*', $e, $e + 1 < $E ? $e + 1 : 0))->view(DType::Int64, [2])]);
    $faults = getrusage()['ru_majflt'] - $m0;
    printf("%s: %s; the other experts' first runs: %s\n", $label, $p->stats($g)['plans'][0]['backend_info']['weights_prefetch'] ?? '?', $faults <= 8 ? 'no major faults' : 'major faults');
    unset($p, $g, $W);
}
?>
--EXPECT--
room: read ahead; the other experts' first runs: no major faults
no room: not read ahead: more than the process may take; the other experts' first runs: major faults
