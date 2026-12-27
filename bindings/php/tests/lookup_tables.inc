<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* round 67 (Frode's rule): a captured tensor the graph only looks rows up in (every use a take along axis 0 with indices from the inputs)
 * stays in host memory on every backend whose device is not host memory; each run sends only the rows it reads. A hand-built graph, not a
 * language model: E1 is only looked up in (it moves), E2 is looked up in and read by a product (tied input and output embeddings: it stays),
 * E3 is looked up in at indices the graph computes from its values (it stays). Per target: the results are bit for bit those of the same graph
 * with E1 already in device memory (it stays there: cleanup 6 deleted the option lookup_tables, which kept every table on the device), the
 * device holds E1's bytes less, the measured counts are the rows the runs read, explain() says where each table is and why; the option is
 * refused. */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Take, MatMul, Transpose, Project, Cast, Max, Reshape};

function lt_table(int $rows, int $cols, float $seed): Buffers\Tensor
{
    $v = [];
    for ($i = 0; $i < $rows * $cols; $i++) $v[] = sin($i * 0.37 + $seed);
    return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$rows, $cols]);
}

/* the device a backend's device name is, for a tensor put there */
function lt_device(string $backend, string $device): object
{
    return str_starts_with($backend, 'ggml') ? new Skein\ggml\Device($device) : new Skein\pjrt\Device($device);
}

function lt_run(string $backend, array $options, ?string $device): void
{
    $e1 = lt_table(1000, 64, 1.0); $e2 = lt_table(50, 64, 2.0); $e3 = lt_table(64, 64, 3.0);
    $tok = new Input('tokens', DType::Int64, [4]);
    $pos = new Input('pos', DType::Int64, [2, 2]);
    $graph = function ($e1) use ($e2, $e3, $tok, $pos) {
        $x = new Take($e1, $tok, 0) + new Reshape(new Take($e2, $pos, 0), [4, 64]);                 // (E2's indices a [2, 2] input: reshaped after the lookup)
        $k = new Cast(new Max(new Cast(new Reshape($pos, [4]), DType::Float32), 0, true), DType::Int64);   // (indices through float values: E3 stays; integers of the inputs alone are computed on the host: lookup_derived.phpt)
        $x = $x + new Take($e3, $k, 0);
        return new Graph(['y' => new MatMul($x, new Transpose($e2, 0, 1)), 'h' => $x]);
    };
    $g = $graph($e1);
    $in = ['tokens' => Buffer::fromString(pack('q*', 3, 999, 0, -1))->view(DType::Int64, [4]), 'pos' => Buffer::fromString(pack('q*', 0, 1, 2, 49))->view(DType::Int64, [2, 2])];
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $res = [];
    $mem = [];
    foreach (['host' => $g, 'device' => $graph($e1->to(lt_device($backend, $device)))] as $mode => $gm) {
        $p = new Project(backend: $backend, options: $options);
        for ($r = 0; $r < 3; $r++) $out = $p->compute($gm, $in);
        $res[$mode] = [$host($out[0])->buffer->toString(), $host($out[1])->buffer->toString()];
        $m = $p->memory($gm);
        $mem[$mode] = array_sum(array_column($m, 'weights'));
        $st = $p->stats($gm)['plans'][0]['lookups'] ?? [];
        $ex = $p->explain($gm);
        if ($mode === 'host') {
            /* (round 96) a device that reads the table where it is (ggml-cuda: mapped for it, the rows gathered there by the indices) has no front and
             * no counts: explain() says so instead. Either way the same line, so that every device prints the same */
            $mapped = str_contains($ex, 'A table only looked up in (1000 x 64 Float32, 250.0 KB) stays in host memory: ' . $device . ' reads the rows each run takes where they are');
            if ($mapped && !$st) echo "1 table on the host: 1000 x 64 Float32, 256000 bytes, its rows as the runs read them\n";
            elseif (count($st) === 1 && "{$st[0]['table']}, {$st[0]['bytes']}, {$st[0]['runs']}, {$st[0]['rows_read']}, {$st[0]['bytes_sent']}" === '1000 x 64 Float32, 256000, 3, 12, 3072' && $st[0]['for'] === $device) echo "1 table on the host: 1000 x 64 Float32, 256000 bytes, its rows as the runs read them\n";
            else echo count($st), " table on the host: {$st[0]['table']}, {$st[0]['bytes']} bytes, {$st[0]['runs']} runs, {$st[0]['rows_read']} rows, {$st[0]['bytes_sent']} bytes sent, for ", $st[0]['for'] === $device ? 'the device' : $st[0]['for'], "\n";
            echo $mapped || str_contains($ex, 'A table only looked up in (1000 x 64 Float32, 250.0 KB) stays in host memory') ? "explain: E1 in host memory\n" : "explain: E1 MISSING\n$ex\n";
            echo str_contains($ex, '(50 x 64 Float32, 12.5 KB) is on ' . $device . ' with the work: the graph also reads it in a') ? "explain: E2 with the work (also read otherwise)\n" : "explain: E2 MISSING\n$ex\n";
            echo str_contains($ex, '(64 x 64 Float32, 16.0 KB) is on ' . $device . ' with the work: the indices of a lookup in it are computed in the graph') ? "explain: E3 with the work (computed indices)\n" : "explain: E3 MISSING\n$ex\n";
        } else {
            echo count($st), " tables on the host with E1 in device memory; ", str_contains($ex, '(1000 x 64 Float32, 250.0 KB) is on ' . $device . ' with the work: it is already in device memory') ? "explain says so\n" : "explain MISSING\n$ex\n";
        }
    }
    echo $res['host'] === $res['device'] ? "results: identical bit for bit\n" : "results: DIFFER\n";
    if ($mem['device'] > 0) {   // (cleanup 10) the table in device memory is the owner's tensor, read where it is: owner + plan holds it once (a plan's copy of it: 512000)
        $owner = 1000 * 64 * 4;
        echo "E1 in device memory is held ", ($mem['device'] + $owner) - $mem['host'] === $owner ? "once" : "as " . (($mem['device'] + $owner) - $mem['host']) . " bytes next to the host mode's weights", " (the owner's ", $owner, " bytes, the plan's weights ", $mem['device'] - $mem['host'], " more than with E1 on the host)\n";
    }
    else echo "weights on the device: the backend does not say its plans' memory\n";
    // (cleanup 6) the option that kept the tables on the device is gone: refused
    try { (new Project(backend: $backend, options: ['lookup_tables' => 'device'] + $options))->compute($g, $in); echo "lookup_tables: accepted\n"; }
    catch (Throwable $e) { echo 'lookup_tables: ', get_class($e), str_contains($e->getMessage(), 'lookup_tables') ? ' naming it' : ': ' . $e->getMessage(), "\n"; }
    // the indices in device memory: moved to the host for the lookup
    if ($device !== null && str_starts_with($backend, 'ggml')) {
        $p = new Project(backend: $backend, options: $options);
        $out = $p->compute($g, ['tokens' => $in['tokens']->to(new Skein\ggml\Device($device)), 'pos' => $in['pos']]);
        echo $host($out[0])->buffer->toString() === $res['host'][0] ? "indices on the device: the same\n" : "indices on the device: DIFFER\n";
    }
    // an index out of range: an error, as the take's own
    try {
        (new Project(backend: $backend, options: $options))->compute($g, ['tokens' => Buffer::fromString(pack('q*', 3, 1000, 0, 1))->view(DType::Int64, [4])] + $in);
        echo "out of range: no error\n";
    } catch (Throwable $e) {   /* (the front's words, or the backend's own check of an input's indices: round 96) */
        echo get_class($e), ': ', preg_match('/^take\(\): index 1000 (is out of bounds for axis 0 with size 1000|\(element 1 of input \d+\) is out of range for an axis of 1000)$/', $e->getMessage()) ? 'take(): index 1000 is out of range for an axis of 1000' : $e->getMessage(), "\n";
    }
}

/* round 68: a block-quantised table (Q8_0, GGUF's layout) read through its conversion (Cast) and only looked up in: the front copies the
 * blocks of the rows each run reads and dequantises them on the host, as libskein's conversion does (llama.cpp's values; the reference
 * backend's), so the device never holds the table. A quantised table also read by a product stays with the work. */
function lt_q8_table(int $rows, int $cols): Skein\Quantized
{
    $b = '';
    for ($r = 0; $r < $rows; $r++) for ($k = 0; $k < $cols / 32; $k++) {
        $b .= Buffer::fromString(pack('g', 0.01 + ($r % 7) * 0.003))->view(DType::Float32, [1])->convert(DType::Float16)->buffer->toString();
        for ($j = 0; $j < 32; $j++) $b .= pack('c', (($r * 31 + $k * 7 + $j * 13) % 255) - 127);
    }
    return new Skein\Quantized(Buffer::fromString($b)->view(DType::UInt8, [strlen($b)]), 'q8_0', [$rows, $cols]);
}

function lt_quant_run(string $backend, array $options, ?string $device, bool $quantProducts = true): void
{
    $q = lt_q8_table(1000, 64);
    $q2 = $quantProducts ? lt_q8_table(50, 64) : lt_table(50, 64, 2.0);   // (a backend without block-quantised products, XLA: a plain tied table)
    $tok = new Input('tokens', DType::Int64, [4]);
    $pos = new Input('pos', DType::Int64, [4]);
    $x = new Take(new Cast($q, DType::Float16), $tok, 0) + new Take(new Cast($q2, DType::Float16), $pos, 0);
    $g = new Graph(['h' => $x * 2.0, 'y' => new MatMul($x, new Transpose(new Cast($q2, DType::Float16), 0, 1))]);
    $in = ['tokens' => Buffer::fromString(pack('q*', 3, 999, 0, -1))->view(DType::Int64, [4]), 'pos' => Buffer::fromString(pack('q*', 0, 1, 2, 49))->view(DType::Int64, [4])];
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $ref = (new Project(backend: 'reference'))->compute($g, $in)[0]->buffer->toString();
    $p = new Project(backend: $backend, options: $options);
    try {
        for ($r = 0; $r < 3; $r++) $out = $p->compute($g, $in);
    } catch (Throwable $e) {
        echo "quantised: ", get_class($e), ' (', str_contains($e->getMessage(), 'Q8_0') ? 'the backend has no Q8_0' : $e->getMessage(), ")\n";
        return;
    }
    $st = $p->stats($g)['plans'][0]['lookups'] ?? [];
    $ex = $p->explain($g);
    echo 'quantised: ', count($st), " table on the host: {$st[0]['table']}, {$st[0]['bytes']} bytes, {$st[0]['rows_read']} rows read, {$st[0]['bytes_sent']} bytes sent (Float16 rows)\n";
    echo str_contains($ex, '(50 x 64 ' . ($quantProducts ? 'Q8_0, 3.3 KB' : 'Float32, 12.5 KB') . ') is on ' . $device . ' with the work: the graph also reads it in a') ? "quantised: the table also read by a product stays with the work\n" : "explain MISSING\n$ex\n";
    echo $host($out[0])->buffer->toString() === $ref ? "quantised: as the reference bit for bit\n" : "quantised: DIFFERS from the reference\n";   /* (cleanup 6: the reference is the oracle; the option that kept the table on the device is gone) */
}
