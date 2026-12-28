--TEST--
devices(): free_memory is what the device has free now, read at each call (backlog: it was the figure read once when the backend found the device, so a user who allocated 256 MB on the card and read devices() again saw the old figure)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!array_intersect(['ggml-cuda:0', 'ggml-vulkan:0'], Skein\backends()['ggml'])) die('skip needs a ggml GPU device'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
$free = function (string $name): int { foreach (Skein\devices() as $d) if ($d['name'] === $name) return $d['free_memory']; return -1; };
$bad = []; $n = 0;
foreach (['ggml-cuda:0', 'ggml-vulkan:0'] as $name) {
    if (!in_array($name, Skein\backends()['ggml'], true)) continue;
    $n++;
    $before = $free($name);
    $t = Buffer::fromString(str_repeat("\0", 256 << 20))->view(DType::Float32, [64 << 20])->to(new Skein\ggml\Device($name));
    $after = $free($name);
    if ($before <= 0 || $before - $after < (200 << 20)) $bad[] = "$name: free $before -> $after with 256 MB held";
    unset($t);
}
echo $bad ? implode("\n", $bad) : "free_memory follows the device on $n device(s)", "\n";
?>
--EXPECTF--
free_memory follows the device on %d device(s)
