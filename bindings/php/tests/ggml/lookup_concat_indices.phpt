--TEST--
lookup tables (tp round 2): a table only looked up in, by indices that are a concatenation of inputs along their first axis (a coalesced run's:
libskein's dynamic batching gives each call an input of its own), stays in host memory as with one input: mapped for the device (ggml-cuda),
or looked up on the host (libskein's front). Neither saw a concatenation as an input, and a Generator over three L4s uploaded its 1 GB embedding
table to the first one for a coalesced prompt chunk, past the project's budget there. Here a 64 MiB table under a 40 MB budget on each GPU
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal'))) die('skip needs a ggml GPU with memory of its own'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Concat, Graph, Input, Project, Take};
$V = 16384; $H = 1024;   // 64 MiB of Float32 (the smallest table ggml-cuda maps)
$row = ''; for ($j = 0; $j < $H; $j++) $row .= pack('g', sin($j * 0.01));
$table = Buffer::fromString(str_repeat($row, $V))->readOnly()->view(DType::Float32, [$V, $H]);
$a = new Input('a', DType::Int64, [1, 3]); $b = new Input('b', DType::Int64, [1, 3]);
$g = new Graph(['y' => new Take($table, new Concat([$a, $b], 0), 0) + 1.0]);   // (the take read by an operation, as a model's embedding is: a take that is an output is not a lookup)
$in = ['a' => Buffer::fromString(pack('q*', 0, 5, 16383))->view(DType::Int64, [1, 3]), 'b' => Buffer::fromString(pack('q*', 77, 1, 9000))->view(DType::Int64, [1, 3])];
$want = (new Project(backend: 'reference'))->compute($g, $in)[0]->toArray();
$bad = [];
foreach (array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')) as $dev) {
    try {
        [$y] = (new Project("ggml:$dev=40M"))->compute($g, $in);
        if ($y->to(Buffers\CpuDevice::get())->toArray() !== $want) $bad[] = "$dev: rows differ from the reference";
    } catch (Skein\DoesNotFitException $e) {
        $bad[] = "$dev: " . substr($e->getMessage(), 0, 200);
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "every GPU: the rows of the reference, the table kept in host memory\n";
?>
--EXPECT--
every GPU: the rows of the reference, the table kept in host memory
