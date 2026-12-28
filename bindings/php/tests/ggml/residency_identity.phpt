--TEST--
ggml: (residency) a tensor is the same tensor only while its object lives: a serving loop that makes a new host tensor per call, at the address the last one had, makes none resident and holds none (the ledger went by the data's address, and ext-buffers hands the same pooled Tensor object out again: 57 'offered' tensors never reused in pipeline_launcher_row.phpt), while a tensor that really is read run after run still becomes resident
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum};

if (getenv('RES_CHILD')) {   // the scenario, run again as a child process with the placement's debug lines on stderr
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$w = Buffer::fromString(str_repeat(pack('f', 0.5), 256 * 256))->view(DType::Float32, [256, 256]);   // (256 KB, read by every run)
$g = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256])) + new Sum(new Input('x', DType::Float32, [64]))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$t = null; $refs = [];
for ($run = 0; $run < 12; $run++) {
    $t = null;   // (freed before the next is made: the next gets the same address)
    $b = Buffer::fromString(str_repeat(pack('f', (float)$run), 64));
    $refs[] = WeakReference::create($b);
    $t = $b->view(DType::Float32, [64]);
    $b = null;
    $y = $p->compute($g, ['w' => $w, 'x' => $t])[0]->toArray();
    if (abs($y - (0.5 * 256 * 256 + 64 * $run)) > 1e-2) echo "run $run: WRONG $y\n";
}
    $t = null;
    echo "buffers of tensors made for one call that something still holds: ", count(array_filter($refs, fn($r) => $r->get() !== null)), "\n";
    echo "the tensor read by every run is on the device: ", $w->buffer->isHostAccessible() ? 'NO, host memory' : 'yes', "\n";
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
$p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, getenv() + ['RES_CHILD' => '1', 'SKEIN_PLACE_DEBUG' => '1']);
$out = stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
proc_close($p);
echo $out;
// (a copy to the device and back, timed: what a candidate costs)
echo "the copy-and-time of candidates: ", preg_match_all('/^residency: the copies take/m', $err), " (the tensor read by every run, once; none for the tensors made for one call)\n";
?>
--EXPECT--
buffers of tensors made for one call that something still holds: 0
the tensor read by every run is on the device: yes
the copy-and-time of candidates: 1 (the tensor read by every run, once; none for the tensors made for one call)
