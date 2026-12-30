--TEST--
ggml: what a run's binding makes of the graph (the state pairs, the results computed in their destinations) is worked out once for a binding, not every run (a Trainer's step binds the same 461 weights and as many results every step); a binding that changes is worked out again, and the values are those of a cold plan
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$f = fn(array $v) => Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, [count($v)]);
$step = new Graph(['w' => new Input('w', DType::Float32, [4]) * 0.5 + new Input('g', DType::Float32, [4])]);   /* (a state updated in place) */
$dev = fn(array $v) => $p->compute(new Graph([new Input('a', DType::Float32, [4]) + 0.0]), ['a' => $f($v)])[0];
$analyses = fn() => array_values($p->stats($step)['plans'])[0]['backend_info']['run_binding_analyses'];

$w0 = [8.0, 16.0, 32.0, 64.0]; $gr = [1.0, 2.0, 3.0, 4.0];
$w = $dev($w0); $g = $f($gr);
$want = $w0; $ok = true;
for ($i = 0; $i < 6; $i++) {
    if ($i === 3) $after2 = $analyses();   /* (the host input g is promoted to the device after a few runs: a changed binding once) */
    $p->computeInto($step, ['w' => $w], ['w' => $w, 'g' => $g]);
    $want = array_map(fn($x, $d) => $x * 0.5 + $d, $want, $gr);
    $ok = $ok && $w->to(Buffers\CpuDevice::get())->toArray() === $want;
}
echo "six steps, values of a cold plan every step: ", $ok ? 'yes' : 'NO', "\n";
echo "analyses over the three identical steps after the third: ", $analyses() - $after2, "\n";
$before = $analyses();

$w2 = $dev($w0); $want2 = $w0;   /* (another tensor of the same shape: bound again) */
$p->computeInto($step, ['w' => $w2], ['w' => $w2, 'g' => $g]);
$want2 = array_map(fn($x, $d) => $x * 0.5 + $d, $want2, $gr);
echo "another tensor: right values ", $w2->to(Buffers\CpuDevice::get())->toArray() === $want2 ? 'yes' : 'NO', "; the first untouched ", $w->to(Buffers\CpuDevice::get())->toArray() === $want ? 'yes' : 'NO', "\n";
echo "analyses of the other binding: ", $analyses() - $before, "\n";
$p->computeInto($step, ['w' => $w2], ['w' => $w2, 'g' => $g]);
echo "analyses of its second run: ", $analyses() - $before, "\n";
$p->computeInto($step, ['w' => $w], ['w' => $w, 'g' => $g]);   /* (back to the first: its own result, as a cold plan makes it) */
$want = array_map(fn($x, $d) => $x * 0.5 + $d, $want, $gr);
echo "back to the first: ", $w->to(Buffers\CpuDevice::get())->toArray() === $want ? 'right' : 'WRONG', "\n";
?>
--EXPECT--
six steps, values of a cold plan every step: yes
analyses over the three identical steps after the third: 0
another tensor: right values yes; the first untouched yes
analyses of the other binding: 1
analyses of its second run: 1
back to the first: right
