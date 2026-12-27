--TEST--
ggml-cuda and ggml-vulkan (cleanup 12): a plan lives no longer than the last graph or project that refers to it: a project made on the card, run, and freed (its graph and its captured table with it) gives the card back its bytes (before: the context's plan cache held the plan and the tensors it captured for the life of the process: 999 -> 999 MiB for a 320 MiB table)
--SKIPIF--
<?php if (!extension_loaded('skein') || !array_intersect(['ggml-cuda:0', 'ggml-vulkan:0'], Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0 or ggml-vulkan:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Full, Graph, Input, Project, Take};
/* what the card holds for this process, MiB. nvidia-smi lists the process's compute memory (ggml-cuda); a Vulkan allocation is a graphics-API
 * one that --query-compute-apps does not list, so there the card's total used memory is read instead (the test runs under the gpu lock: nothing
 * else of ours moves it, and the table is 320 MiB against a 48 MiB tolerance) */
$card = function (): float {
    foreach (explode("\n", (string)shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits')) as $l) {
        $f = array_map('trim', explode(',', $l));
        if (count($f) == 2 && (int)$f[0] == getmypid()) return (float)$f[1];
    }
    return (float)trim((string)shell_exec('nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits'));
};
$run = function (string $dev) {
    $p = new Project(['ggml:' . $dev]);
    $ids = new Input('ids', DType::Int32, [2]);
    $T = $p->compute(new Full([327680, 256], 0.5, DType::Float32));   // 320 MiB: more than the 256 MiB of freed buffers the plugin keeps for reuse
    $g = new Graph(['y' => new Take($T, $ids, 0)]);
    return $p->compute($g, ['ids' => Buffer::fromString(pack('l*', 1, 2))->view(DType::Int32, [2])])[0]->toArray()[0][0] ?? 0;
};
foreach (['ggml-cuda:0', 'ggml-vulkan:0'] as $dev) {
    if (!in_array($dev, Skein\backends()['ggml'], true)) continue;
    $run($dev);   // (once: the card's fixed memory and the device's working memory are in the baseline)
    gc_collect_cycles();
    $base = $card();
    $r = $run($dev);
    gc_collect_cycles();
    $after = $card();
    // the allocator's granularity: the device's working memory (grown to the largest plan, kept for the next: the same after a second run as after the first)
    // and the driver's rounding: 48 MiB
    echo "$dev: run $r, the card gives the table back: ", $after - $base < 48 ? 'yes' : "no ($base -> $after MiB)", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:0: run 0.5, the card gives the table back: yes\n)*ggml-[a-z]+:0: run 0.5, the card gives the table back: yes
