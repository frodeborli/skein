--TEST--
ggml: (archs2) a table only looked up in at indices the graph computes from its inputs alone (the hashed n-gram rows of qwen4exp: Int64 products, xor and remainders of the tokens) stays in the mapped file: libskein's front computes the integer subgraph on the host (the reference backend's Int64, exact), reads the rows from the mapping in their stored format and sends them as an input, so that the device runs no integer operation it cannot do exactly (ggml computes integers in Float32: "mul of integers not proven within 2^24") and never holds the table; the rows read per run are counted
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal'))) die('skip needs a ggml GPU with memory of its own');
if (!is_readable('/proc/self/status') || !preg_grep('/^RssAnon/', file('/proc/self/status'))) die('skip needs /proc/self/status (RssAnon)'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{BitwiseXor, Full, Graph, Input, Mul, Project, Remainder, Reshape, Take};
$anon = fn() => (int)preg_replace('/\D/', '', current(preg_grep('/^RssAnon/', file('/proc/self/status')))) * 1024;
$V = 524288; $H = 64;   // 128 MiB of Float32 in a file
$f = tempnam(sys_get_temp_dir(), 'skein-hash-');
register_shutdown_function(fn() => @unlink($f));
$h = fopen($f, 'w');
for ($r = 0; $r < $V; $r += 1024) {
    $chunk = '';
    for ($i = $r; $i < $r + 1024; $i++) $chunk .= pack('g', $i) . str_repeat(pack('g', 0.5), $H - 1);
    fwrite($h, $chunk);
}
fclose($h);
$table = Buffer::fromFile($f)->view(DType::Float32, [$V, $H]);
$tokens = new Input('tokens', DType::Int64, [6]);
$prev = new Input('prev', DType::Int64, [1]);
$mix = new BitwiseXor(new Mul($tokens, new Full([], 1500450271, DType::Int64)), new Mul(new Reshape($prev, [1]), new Full([], 805306457, DType::Int64)));   // (products far past 2^24)
$idx = new Remainder($mix, new Full([], $V, DType::Int64));
$g = new Graph(['y' => new Take($table, $idx, 0) + 1.0, 'next' => $tokens + 1]);
$in = ['tokens' => Tensor::fromArray([5, 4001, 7, 262143, 12, 90000], DType::Int64), 'prev' => Tensor::fromArray([262142], DType::Int64)];
$want = (new Project(backend: 'reference'))->compute($g, $in);
$bad = [];
foreach (array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')) as $dev) {
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    // (the device started first, by one tiny run: its start is not the table's. Since compiler 4 the device's start makes cuBLAS's handle and
    // workspace at once, an error instead of ggml's abort on a full card, and cuBLAS's host side is about 18 MB of anonymous memory)
    $p->compute(new Graph(['z' => new Input('w', DType::Float32, [4]) + 1.0]), ['w' => Tensor::fromArray([1.0, 2.0, 3.0, 4.0], DType::Float32)]);
    $a0 = $anon();
    for ($r = 0; $r < 3; $r++) $got = $p->compute($g, $in);
    $grew = $anon() - $a0;
    $host = fn($t) => $t->to(Buffers\CpuDevice::get())->toArray();
    echo $host($got[0]) === $host($want[0]) && $host($got[1]) === $host($want[1]) ? "$dev: the reference's rows and results\n" : "$dev: DIFFERS from the reference\n";
    echo $grew < $V * $H * 4 / 8 ? "$dev: anonymous memory less than an eighth of the table\n" : "$dev: anonymous memory $grew, a copy of the table?\n";
    $st = $p->stats($g)['plans'][0]['lookups'] ?? [];
    echo count($st) === 1 ? "$dev: 1 table on the host: {$st[0]['bytes']} bytes, {$st[0]['runs']} runs, {$st[0]['rows_read']} rows read, {$st[0]['bytes_sent']} bytes sent\n" : "$dev: lookups: " . json_encode($st) . "\n";
    break;
}
?>
--EXPECTF--
%s: the reference's rows and results
%s: anonymous memory less than an eighth of the table
%s: 1 table on the host: 134217728 bytes, 3 runs, 18 rows read, 4608 bytes sent
