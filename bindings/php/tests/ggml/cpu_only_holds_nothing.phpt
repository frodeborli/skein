--TEST--
ggml (compiler 4): a process whose graphs all run on ggml-cpu holds nothing on any card: the plugin lists the GPUs without starting them (ggml-cuda: NVML reads a card by its PCI bus id, no CUDA context; ggml-vulkan: its physical device, no VkDevice), and a device starts at its first plan or buffer, as PyTorch makes a device's context at its first use. SkeinApp's project on ggml:ggml-cpu:0 took 719 MiB of the 3090 through CUDA, and 433 MiB through Vulkan with CUDA_VISIBLE_DEVICES empty (267 MiB through CUDA here, listing the devices). Each case a process of its own, measured per process with nvidia-smi (CUDA and Vulkan contexts alike), with Vulkan's drivers out of the children (VK_ICD_FILENAMES, VK_DRIVER_FILES): a Vulkan instance, which listing a Vulkan device needs, is the NVIDIA driver's 4 MiB on the card whatever is asked of it (a C program of vkCreateInstance alone, with vkEnumeratePhysicalDevices, with each device's properties and memory properties: 4 MiB each)
--SKIPIF--
<?php if (!extension_loaded('skein') || !(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin');
if (!trim((string)@shell_exec('nvidia-smi -L 2>/dev/null'))) die('skip needs nvidia-smi'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
/* what process $pid holds on the cards: nvidia-smi's process table (compute and graphics contexts) */
$held = function (int $pid): int {
    $mib = 0;
    foreach (explode("\n", (string)shell_exec('nvidia-smi 2>/dev/null')) as $l)
        if (preg_match('/^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+\S+\s+.*?(\d+)MiB\s*\|$/', $l, $m) && (int)$m[1] === $pid) $mib += (int)$m[2];
    return $mib;
};
if ($mode = getenv('CPU_CHILD')) {
    if ($mode === 'devices') Skein\devices();
    if ($mode === 'backends') Skein\backends();
    if ($mode === 'cpu') {
        Skein\devices();
        $x = Buffer::fromString(str_repeat(pack('g', 0.5), 64 * 64))->view(DType::Float32, [64, 64]);
        [$y] = (new Project('ggml:ggml-cpu:0'))->compute(new Graph(['y' => new MatMul(new Input('x', DType::Float32, [64, 64]), new Input('w', DType::Float32, [64, 64]))]), ['x' => $x, 'w' => $x]);
        if ($y->toArray()[0][0] != 16.0) echo "wrong product\n";
    }
    echo $held(getmypid()), "\n";
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
foreach (['the extension loaded' => 'load', 'Skein\devices()' => 'devices', 'Skein\backends()' => 'backends', 'a product on ggml:ggml-cpu:0' => 'cpu'] as $what => $mode) {
    $p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, getenv() + ['CPU_CHILD' => $mode, 'SKEIN_PROFILE' => 'none', 'VK_ICD_FILENAMES' => '/dev/null', 'VK_DRIVER_FILES' => '/dev/null']);
    $out = trim(stream_get_contents($pipes[1])); stream_get_contents($pipes[2]); proc_close($p);
    echo "$what: ", $out === '0' ? 'nothing on the cards' : "$out MiB on the cards", "\n";
}
?>
--EXPECT--
the extension loaded: nothing on the cards
Skein\devices(): nothing on the cards
Skein\backends(): nothing on the cards
a product on ggml:ggml-cpu:0: nothing on the cards
