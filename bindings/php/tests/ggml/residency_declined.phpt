--TEST--
ggml: (residency) a host tensor read by every run whose copies are a small share of the run is not copied to the device and back to be measured again in every run: the decision "not worth it" is asked again after 2, 4, 8 ... runs
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum, MatMul};

if (getenv('RES_CHILD')) {   // the scenario, run again as a child process with the placement's debug lines on stderr
    $gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
    $k = 512;
    $w = Buffer::fromString(pack('f*', ...array_fill(0, $k * $k, 0.001)))->view(DType::Float32, [$k, $k]);   // (1 MB, read by every run)
    $x = new Input('w', DType::Float32, [$k, $k]);
    $y = $x;
    for ($i = 0; $i < 3000; $i++) $y = new MatMul($y, $x);   // (work for a device: the copies are far below a sixteenth of it)
    $g = new Graph(['y' => new Sum($y)]);
    $p = new Project(backend: 'ggml', options: ['device' => $gpu]);
    for ($run = 0; $run < 40; $run++) $p->compute($g, ['w' => $w]);
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
$p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, getenv() + ['RES_CHILD' => '1', 'SKEIN_PLACE_DEBUG' => '1']);
stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
proc_close($p);
$n = preg_match_all('/^residency: the copies take .*not made resident/m', $err);
echo "declined: ", $n >= 1 ? 'at least once' : "never ($n)", "\n";
echo "measured again in a run of the 40: ", $n <= 8 ? 'a few times at most' : "$n times", "\n";
?>
--EXPECT--
declined: at least once
measured again in a run of the 40: a few times at most
