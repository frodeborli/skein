--TEST--
ggml: (residency) a Tensor used by plans and by eager operators in turn is not copied both ways at every step: an operator that takes it back from the device counts as a decline, and the next offer is 2, 4, 8 ... runs off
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
    $x = Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(DType::Float32, [4]);
    $g = new Graph(['y' => new Sum(new Input('x', DType::Float32, [4]) * 2.0)]);
    $p = new Project(backend: 'ggml', options: ['device' => $gpu]);
    for ($step = 0; $step < 40; $step++) {
        $y = $p->compute($g, ['x' => $x])[0]->toArray();   // (a plan reads it ...)
        $p->compute($g, ['x' => $x]);
        $z = ($x + 1.0)->toArray();                       // (... and an operator does)
    }
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
$p = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, getenv() + ['RES_CHILD' => '1', 'SKEIN_PLACE_DEBUG' => '1']);
stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
proc_close($p);
$up = preg_match_all('/^residency: offered /m', $err);
$back = preg_match_all('/^residency: given back to the host/m', $err);
echo "copied up, at most: ", $up <= 8 ? 'a few times' : "$up times", "\n";
echo "taken back, at most: ", $back <= 8 ? 'a few times' : "$back times", "\n";
echo "and at least once: ", $up >= 1 && $back >= 1 ? 'yes' : "no ($up, $back)", "\n";
?>
--EXPECT--
copied up, at most: a few times
taken back, at most: a few times
and at least once: yes
