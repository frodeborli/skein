<?php
/* round 67 (Frode's rule): a captured tensor the graph only looks rows up in (every use a take along axis 0 with indices from the inputs)
 * stays in host memory on every backend whose device is not host memory; each run sends only the rows it reads. A hand-built graph, not a
 * language model: E1 is only looked up in (it moves), E2 is looked up in and read by a product (tied input and output embeddings: it stays),
 * E3 is looked up in at indices the graph computes (it stays). Per target: the results are bit for bit those with the option lookup_tables:
 * "device" (the tables on the device), the device holds E1's bytes less, the measured counts are the rows the runs read, explain() says
 * where each table is and why. */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Take, MatMul, Transpose, Project, Cast, Max, Reshape};

function lt_table(int $rows, int $cols, float $seed): Buffers\Tensor
{
    $v = [];
    for ($i = 0; $i < $rows * $cols; $i++) $v[] = sin($i * 0.37 + $seed);
    return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$rows, $cols]);
}

function lt_run(string $backend, array $options, ?string $device): void
{
    $e1 = lt_table(1000, 64, 1.0); $e2 = lt_table(50, 64, 2.0); $e3 = lt_table(64, 64, 3.0);
    $tok = new Input('tokens', DType::Int64, [4]);
    $pos = new Input('pos', DType::Int64, [2, 2]);
    $x = new Take($e1, $tok, 0) + new Reshape(new Take($e2, $pos, 0), [4, 64]);                 // (E2's indices a [2, 2] input: reshaped after the lookup)
    $k = new Cast(new Max(new Reshape($pos, [4]), 0, true), DType::Int64);                      // (a computed index: E3 stays)
    $x = $x + new Take($e3, $k, 0);
    $g = new Graph(['y' => new MatMul($x, new Transpose($e2, 0, 1)), 'h' => $x]);
    $in = ['tokens' => Buffer::fromString(pack('q*', 3, 999, 0, -1))->view(DType::Int64, [4]), 'pos' => Buffer::fromString(pack('q*', 0, 1, 2, 49))->view(DType::Int64, [2, 2])];
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $res = [];
    $mem = [];
    foreach (['host' => [], 'device' => ['lookup_tables' => 'device']] as $mode => $extra) {
        $p = new Project(backend: $backend, options: $extra + $options);
        for ($r = 0; $r < 3; $r++) $out = $p->compute($g, $in);
        $res[$mode] = [$host($out[0])->buffer->toString(), $host($out[1])->buffer->toString()];
        $m = $p->memory($g);
        $mem[$mode] = array_sum(array_column($m, 'weights'));
        $st = $p->stats($g)['plans'][0]['lookups'] ?? [];
        $ex = $p->explain($g);
        if ($mode === 'host') {
            echo count($st), " table on the host: {$st[0]['table']}, {$st[0]['bytes']} bytes, {$st[0]['runs']} runs, {$st[0]['rows_read']} rows, {$st[0]['bytes_sent']} bytes sent, for ", $st[0]['for'] === $device ? 'the device' : $st[0]['for'], "\n";
            echo str_contains($ex, 'A table only looked up in (1000 x 64 Float32, 250.0 KB) stays in host memory') ? "explain: E1 in host memory\n" : "explain: E1 MISSING\n$ex\n";
            echo str_contains($ex, '(50 x 64 Float32, 12.5 KB) is on ' . $device . ' with the work: the graph also reads it in a') ? "explain: E2 with the work (also read otherwise)\n" : "explain: E2 MISSING\n$ex\n";
            echo str_contains($ex, '(64 x 64 Float32, 16.0 KB) is on ' . $device . ' with the work: the indices of a lookup in it are computed in the graph') ? "explain: E3 with the work (computed indices)\n" : "explain: E3 MISSING\n$ex\n";
        } else {
            echo count($st), " tables on the host with lookup_tables: \"device\"; ", str_contains($ex, '(1000 x 64 Float32, 250.0 KB) is on ' . $device . ' with the work: the option lookup_tables: "device" keeps it there') ? "explain says so\n" : "explain MISSING\n$ex\n";
        }
    }
    echo $res['host'] === $res['device'] ? "results: identical bit for bit\n" : "results: DIFFER\n";
    if ($mem['device'] > 0) echo "weights on the device: ", $mem['device'] - $mem['host'], " bytes fewer (E1: 256000)\n";
    else echo "weights on the device: the backend does not say its plans' memory\n";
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
    } catch (Throwable $e) {
        echo get_class($e), ': ', $e->getMessage(), "\n";
    }
}
