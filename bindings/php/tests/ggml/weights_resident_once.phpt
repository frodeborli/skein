--TEST--
ggml-cuda (cleanup 10): a weight that is a captured tensor already on the plan's own device (a table the graph takes rows of) is read where it is, not copied into a weight buffer of the plan's own: the card holds it once (it was held twice, 593.5 MB for qwen3-0.6b's 296.8 MB embedding); freeing the owner's PHP handle while the plan exists does not free the memory under it (the pin's release when the plan goes cannot be tested from PHP: a plan and the tensors it captured outlive the project, the graph and the handles in this process, with the copy as before the change: 1383 -> 1383 MiB on the old build, 999 -> 999 now); a write between runs (a run into it, PHP) is what the next run reads
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Full, Graph, Input, Project, Take};
/* the process's use of the card as the driver counts it (nvidia-smi, MiB); -1: not listed */
$card = function (): float {
    foreach (explode("\n", (string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits')) as $l) {
        $f = array_map('trim', explode(',', $l));
        if (count($f) == 2 && (int)$f[0] == getmypid()) return (float)$f[1];
    }
    return -1;
};
$p = new Project(['ggml:ggml-cuda:0']);
$ids = new Input('ids', DType::Int32, [2]);
$take = fn($T) => new Graph(['y' => new Take($T, $ids, 0)]);
$rows = fn(array $r) => ['ids' => Buffer::fromString(pack('l*', ...$r))->view(DType::Int32, [count($r)])];
$first = fn($y) => json_encode($y->toArray()[0][0] ?? $y->toArray()[0]);

// a table of 64 MiB made on the card; a small graph first, so that the card's own fixed memory is in the figure
$T = $p->compute(new Full([65536, 256], 0.5, DType::Float32));
$p->compute($take($p->compute(new Full([8, 4], 0.0, DType::Float32))), $rows([0, 1]));
$g = $take($T);
$before = $card();
$y = $p->compute($g, $rows([2, 3]))[0];   // the plan of the table's graph is made
$after = $card();
echo "y: ", $first($y), "\n";
echo "the card holds the table once: ", $before > 0 && $after - $before < 8 ? 'yes' : "no ($before -> $after MiB)", "\n";
unset($y, $T);
gc_collect_cycles();
echo "after the handle: ", $first($p->compute($g, $rows([5, 6]))[0]), "\n";

// a write between runs: a run into the table, then PHP
$T2 = $p->compute(new Full([1024, 16], 1.0, DType::Float32));
$g2 = $take($T2);
echo "first: ", $first($p->compute($g2, $rows([3, 4]))[0]), "\n";
$s = new Input('s', DType::Float32, [1024, 16]);
$p->computeInto(new Graph(['y' => $s * 2.0]), ['y' => $T2], ['s' => Buffer::fromString(str_repeat(pack('f', 1.0), 1024 * 16))->view(DType::Float32, [1024, 16])]);
echo "after a run into it: ", $first($p->compute($g2, $rows([3, 4]))[0]), "\n";
$T2[3][0] = 5.0;
echo "after PHP wrote it: ", $first($p->compute($g2, $rows([3, 4]))[0]), "\n";
?>
--EXPECT--
y: 0.5
the card holds the table once: yes
after the handle: 0.5
first: 1
after a run into it: 2
after PHP wrote it: 5
