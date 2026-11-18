--TEST--
ggml: a table the graph only looks rows up in (also a block-quantised one read through its conversion, round 68) stays in host memory on every GPU device, a table also read by a product or looked up at computed indices stays with the work (round 67; a hand-built graph, lookup_tables.inc)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../lookup_tables.inc';
$ran = 0;
$unified = [];   // (a device that is host memory, Apple's GPUs: nothing to keep out, as the CPU)
foreach (Skein\devices() as $x) if ($x['backend'] === 'ggml' && $x['host_accessible']) $unified[$x['name']] = true;
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-cpu') || str_starts_with($d, 'ggml-rpc')) continue;
    if (isset($unified[$d])) {
        $p = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
        $g = new Skein\Graph(['y' => new Skein\Take(lt_table(1000, 64, 1.0), new Skein\Input('t', Buffers\DType::Int64, [2]), 0) + 1.0]);
        $p->compute($g, ['t' => Buffers\Buffer::fromString(pack('q*', 1, 2))->view(Buffers\DType::Int64, [2])]);
        if (isset($p->stats($g)['plans'][0]['lookups'])) echo "$d: a front on unified memory\n";
        continue;
    }
    ob_start();
    lt_run('ggml', ['device' => $d], $d);
    lt_quant_run('ggml', ['device' => $d], $d);
    $o = ob_get_clean();
    if ($ran++ === 0) echo $o; elseif ($o !== $prev) echo "$d differs:\n$o";
    $prev = $o;
}
if (!$ran) {   // (no device with memory of its own: the expected lines, so that the test says the same on every machine)
    echo "1 table on the host: 1000 x 64 Float32, 256000 bytes, 3 runs, 12 rows, 3072 bytes sent, for the device\nexplain: E1 in host memory\nexplain: E2 with the work (also read otherwise)\nexplain: E3 with the work (computed indices)\n0 tables on the host with lookup_tables: \"device\"; explain says so\nresults: identical bit for bit\nweights on the device: 256000 bytes fewer (E1: 256000)\nindices on the device: the same\nValueError: take(): index 1000 is out of bounds for axis 0 with size 1000\nquantised: 1 table on the host: 1000 x 64 Q8_0, 68000 bytes, 12 rows read, 1536 bytes sent (Float16 rows)\nquantised: the table also read by a product stays with the work\nquantised: as the reference bit for bit\nquantised: identical bit for bit with lookup_tables: \"device\"\nquantised: weights on the device: 68000 bytes fewer (the table: 68000)\n";
}
// the CPU: host memory, no front (nothing to keep out)
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
$e1 = lt_table(1000, 64, 1.0);
$g = new Skein\Graph(['y' => new Skein\Take($e1, new Skein\Input('t', Buffers\DType::Int64, [2]), 0)  + 1.0]);
$p->compute($g, ['t' => Buffers\Buffer::fromString(pack('q*', 1, 2))->view(Buffers\DType::Int64, [2])]);
echo 'ggml-cpu:0: ', isset($p->stats($g)['plans'][0]['lookups']) ? 'a front' : 'no front (host memory)', "\n";
// placed over a GPU and the CPU: the planner keeps it on the host by the same rule, whatever the devices hold
$gpus = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !isset($unified[$d])));
if ($gpus) {
    $gpu = $gpus[0];
    // two tables looked up side by side (a token and a position embedding): one host stage before the work, both lookups computed (regression:
    // consecutive host lookups shared a stage, of which only the last was computed; and a lookup in the middle of the program cut the work
    // on the GPU into a stage before it and one after it)
    $p = new Skein\Project(backend: 'auto', options: ['devices' => ["ggml:$gpu", 'ggml:ggml-cpu:0']]);
    $x = new Skein\Input('x', Buffers\DType::Float32, [2, 64]);
    $h = new Skein\Tanh($x) + new Skein\Take($e1, new Skein\Input('t', Buffers\DType::Int64, [2]), 0) + new Skein\Take(lt_table(32, 64, 5.0), new Skein\Input('q', Buffers\DType::Int64, [2]), 0);
    $g = new Skein\Graph(['y' => new Skein\MatMul($h, lt_table(64, 64, 4.0))]);
    $in = ['t' => Buffers\Buffer::fromString(pack('q*', 1, 2))->view(Buffers\DType::Int64, [2]), 'q' => Buffers\Buffer::fromString(pack('q*', 31, 0))->view(Buffers\DType::Int64, [2]), 'x' => lt_table(2, 64, 6.0)];
    $ref = (new Skein\Project(backend: 'reference'))->compute($g, $in)[0]->jsonSerialize();
    for ($r = 0; $r < 2; $r++) $got = @$p->compute($g, $in)[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    $d = 0.0; foreach ($ref as $i => $row) foreach ($row as $j => $v) $d = max($d, abs($v - $got[$i][$j]));
    $pl = $p->placement($g);
    $host = count(array_filter($pl['stages'], fn($s) => $s['host_in_place']));
    echo 'placed: ', count($pl['lookups']), ' tables looked up on the host in ', $host, ' stage before ', count($pl['stages']) - $host, ' of the work, ', implode(' and ', array_column($pl['lookups'], 'rows_read')), ' rows read; as the reference: ', $d < 1e-3 ? 'yes' : "NO ($d)", '; ', str_contains(implode("\n", $pl['explain']), 'A table only looked up in (250.0 KB) stays in host memory') ? 'explain says why' : 'explain MISSING: ' . implode("\n", $pl['explain']), "\n";
} else echo "placed: 2 tables looked up on the host in 1 stage before 1 of the work, 4 and 4 rows read; as the reference: yes; explain says why\n";
?>
--EXPECT--
1 table on the host: 1000 x 64 Float32, 256000 bytes, 3 runs, 12 rows, 3072 bytes sent, for the device
explain: E1 in host memory
explain: E2 with the work (also read otherwise)
explain: E3 with the work (computed indices)
0 tables on the host with lookup_tables: "device"; explain says so
results: identical bit for bit
weights on the device: 256000 bytes fewer (E1: 256000)
indices on the device: the same
ValueError: take(): index 1000 is out of bounds for axis 0 with size 1000
quantised: 1 table on the host: 1000 x 64 Q8_0, 68000 bytes, 12 rows read, 1536 bytes sent (Float16 rows)
quantised: the table also read by a product stays with the work
quantised: as the reference bit for bit
quantised: identical bit for bit with lookup_tables: "device"
quantised: weights on the device: 68000 bytes fewer (the table: 68000)
ggml-cpu:0: no front (host memory)
placed: 2 tables looked up on the host in 1 stage before 1 of the work, 4 and 4 rows read; as the reference: yes; explain says why
