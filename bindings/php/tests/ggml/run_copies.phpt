--TEST--
ggml: a run's copies between host and device queued without waiting, one wait for the run (round 84): host inputs that change from run to run (an Int64 one held as Int32, a Float32 one) are read as each run has them; results into host destinations (an Int64 one held as Int32 and converted back, a Float32 one) and into a device destination are each run's; a run whose indices computed in the graph are out of range fails and leaves its host destinations as they were. Every result equals the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Mul, Take};
$table = Buffer::fromString(pack('g*', ...array_map(fn($i) => $i * 0.5, range(0, 63))))->view(DType::Float32, [32, 2]);
$ids = new Input('ids', DType::Int64, [2]);
$x = new Input('x', DType::Float32, [2]);
$g = new Graph(['rows' => new Take($table, $ids), 'next' => new Add($ids, 1), 'scaled' => new Mul($x, 3.0)]);
$host = fn(DType $t, array $s) => (new Buffer(array_product($s) * $t->byteSize()))->view($t, $s);
$flat = fn($t) => array_values(unpack($t->dtype === DType::Int64 ? 'q*' : 'g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString()));
$bad = [];
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $ref = new Project(backend: 'reference');
    $into = ['rows' => $host(DType::Float32, [2, 2]), 'next' => $host(DType::Int64, [2]), 'scaled' => $host(DType::Float32, [2])->to(new Skein\ggml\Device($dev))];
    $idsT = Buffer::fromString(pack('q*', 0, 0))->view(DType::Int64, [2]);
    $xT = Buffer::fromString(pack('g*', 0, 0))->view(DType::Float32, [2]);
    for ($r = 0; $r < 40; $r++) {   /* the same host tensors, their contents changed before each run */
        Skein\copy_into($idsT, Buffer::fromString(pack('q*', $r % 32, (7 * $r + 3) % 32))->view(DType::Int64, [2]));
        Skein\copy_into($xT, Buffer::fromString(pack('g*', $r * 0.25, -$r))->view(DType::Float32, [2]));
        $in = ['ids' => $idsT, 'x' => $xT];
        $p->computeInto($g, $into, $in);
        $want = $ref->compute($g, $in);
        foreach (['rows', 'next', 'scaled'] as $k => $n) if ($flat($into[$n]) !== $flat($want[$k])) { $bad[] = "$dev run $r $n: " . json_encode($flat($into[$n])) . ' for ' . json_encode($flat($want[$k])); break 2; }
    }
    $before = $flat($into['next']);
    /* indices computed in the graph out of range: found after the run, its results not given */
    try { $p->computeInto(new Graph(['rows' => new Take($table, new Add($ids, 30)), 'next' => new Add($ids, 1)]), ['rows' => $into['rows'], 'next' => $into['next']], ['ids' => $idsT]); $bad[] = "$dev: no error for an index out of range"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'out of range')) $bad[] = "$dev: " . $e->getMessage(); }
    if ($flat($into['next']) !== $before) $bad[] = "$dev: a failed run wrote its destination: " . json_encode($flat($into['next'])) . ' was ' . json_encode($before);
}
echo $bad ? implode("\n", $bad) . "\n" : "done\n";
?>
--EXPECT--
done
