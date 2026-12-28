--TEST--
ggml: (residency) a host Tensor a plan reads in run after run becomes resident also while another process keeps the card busy (the copies are compared with the plan's shortest run, not with a run the other process slowed down)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no CUDA device');
if (!is_readable('/proc/self/cmdline')) die('skip needs /proc'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project, Sum};

// the other process: the same php with the same extensions, a loop of large products on the same card until the stop file is gone
$stop = tempnam(sys_get_temp_dir(), 'busy');
$script = tempnam(sys_get_temp_dir(), 'busy') . '.php';
file_put_contents($script, '<?php use Buffers\{Buffer, DType}; use Skein\{Graph, Input, MatMul, Project};
$stop = $argv[1]; $n = 3072;
$a = Buffer::fromString(str_repeat(pack("f", 0.001), $n * $n))->view(DType::Float32, [$n, $n]);
$x = new Input("a", DType::Float32, [$n, $n]); $g = new Graph(["y" => new MatMul($x, $x)]);
$p = new Project(backend: "ggml", options: ["device" => "ggml-cuda:0"]);
$p->compute($g, ["a" => $a]); echo "ready\n"; $t = microtime(true);
while (file_exists($stop) && microtime(true) - $t < 120) $p->compute($g, ["a" => $a]);');
$cmd = array_slice(explode("\0", rtrim(file_get_contents('/proc/self/cmdline'), "\0")), 0, -1);   // (php and its options, without this script)
$burner = proc_open([...$cmd, $script, $stop], [1 => ['pipe', 'w']], $pipes);
if (trim(fgets($pipes[1])) !== 'ready') { echo "the other process did not start\n"; return; }

$n = 256 * 256;   // 256 KB each
$mk = fn(float $v) => Buffer::fromString(pack('f*', ...array_fill(0, $n, $v)))->view(DType::Float32, [256, 256]);
$w1 = $mk(1.0); $w2 = $mk(2.0);
$g1 = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 2.0 + new Input('b', DType::Float32, [256, 256]))]);
$g2 = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 3.0 + new Input('b', DType::Float32, [256, 256]))]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
for ($run = 0; $run < 12; $run++) {
    $b = $mk((float)$run);
    $p->compute($g1, ['w' => $w1, 'b' => $b]);
    $p->compute($g2, ['w' => $w2, 'b' => $b]);
}
unlink($stop);
proc_close($burner);
unlink($script);
echo "the first weight is on the device: ", $w1->buffer->isHostAccessible() ? 'no' : 'yes', "\n";
echo "the second is too: ", $w2->buffer->isHostAccessible() ? 'no, host memory' : 'yes', "\n";
?>
--EXPECT--
the first weight is on the device: yes
the second is too: yes
