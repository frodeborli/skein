--TEST--
ggml (cleanup): a placement plans from shapes and never reads tensor data: large, writable file-backed inputs and destinations leave the process's peak resident memory (VmHWM, file-backed pages included) unchanged (issue #24: Project::placement() took a snapshot copy of each writable host Tensor)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? []) || !is_readable('/proc/self/status')) die('skip needs ggml-cpu:0 and /proc'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Exp, Graph, Input, Project, Sum};

// VmHWM, not RssFile: the old code's snapshot pages were released again before placement() returned, so RssFile looked unchanged afterwards.
function peak_mb(): int {
    preg_match('/VmHWM:\s+(\d+)/', file_get_contents('/proc/self/status'), $m);
    return intdiv((int)$m[1], 1024);
}
$n = 1 << 27;   // 512 MB of Float32 per tensor
$file = tempnam(sys_get_temp_dir(), 'skp');
$big = Buffer::createFile($file, $n * 4);
unlink($file);
$x = $big->view(DType::Float32, [$n]);
$out = Buffer::createFile($file = tempnam(sys_get_temp_dir(), 'skq'), 4);
unlink($file);
$g = new Graph(['y' => new Sum(new Exp(new Input('x', DType::Float32, [$n])))]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$p->add($g);
$before = peak_mb();
$p->placement($g, ['x' => $x]);
$p->placement($g, ['x' => $x], ['y' => $out->view(DType::Float32, [])]);
$grew = peak_mb() - $before;
echo $grew < 64 ? "unchanged\n" : "peak memory grew by $grew MB\n";
?>
--EXPECT--
unchanged
