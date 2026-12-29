--TEST--
ggml: Skein\defer_runs() also defers the runs of a placed project: a plan that runs as one program on the device returns once its work is queued (its results stay on the device), as the same plan does in a project on that device alone, and the results are the same
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no CUDA device'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, MatMul, Project};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')))[0];
$dev = new Skein\ggml\Device($gpu);
$n = 2048;
$w = Buffer::fromString(str_repeat(pack('g*', 0.0003, 0.0004, 0.0005, 0.0006), $n * $n / 4))->view(DType::Float32, [$n, $n])->to($dev);
$x = new Input('x', DType::Float32, [$n, $n]);
$wi = new Input('w', DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 6; $i++) $y = new MatMul($y, $wi);   // (work for a device: a few milliseconds a run)
$g = new Graph(['y' => $y]);
$start = Buffer::fromString(str_repeat(pack('g*', 1.0, 2.0, 3.0, 4.0), $n * $n / 4))->view(DType::Float32, [$n, $n]);
$runs = 8;
foreach (['alone' => ['device' => $gpu], 'placed' => ['devices' => ["ggml:$gpu" => 1024 * 1048576, 'reference:cpu']]] as $name => $options) {
    $p = new Project(backend: 'ggml', options: $options);
    $a = $start->to($dev); $b = Buffer::fromString(str_repeat("\0", 4 * $n * $n))->view(DType::Float32, [$n, $n])->to($dev);
    for ($s = 0; $s < 2; $s++) $p->computeInto($g, ['y' => $s % 2 ? $a : $b], ['x' => $s % 2 ? $b : $a, 'w' => $w]);   // (the plan made, and both of the two bindings the timed runs alternate, warm)
    Skein\ready($a); Skein\ready($b);
    $ratio[$name] = 1.0;
    for ($rep = 0; $rep < 3; $rep++) {   // (the best of three: another process on the card slows one repetition, never all)
        $t0 = hrtime(true);
        $was = Skein\defer_runs(true);
        for ($s = 0; $s < $runs; $s++) $p->computeInto($g, ['y' => $s % 2 ? $a : $b], ['x' => $s % 2 ? $b : $a, 'w' => $w]);
        Skein\defer_runs($was);
        $queued = hrtime(true) - $t0;
        Skein\ready($a); Skein\ready($b);
        $total = hrtime(true) - $t0;
        $result[$name] = md5($b->to(CpuDevice::get())->buffer->toString() . $a->to(CpuDevice::get())->buffer->toString());
        $ratio[$name] = min($ratio[$name], $queued / $total);
    }
}
echo "the same results: ", $result['alone'] === $result['placed'] ? 'yes' : 'NO', "\n";
echo "alone returns before the work is done: ", $ratio["alone"] < 0.5 ? 'yes' : sprintf('NO (%.2f)', $ratio['alone']), "\n";
echo "placed returns before the work is done: ", $ratio["placed"] < 0.5 ? 'yes' : sprintf('NO (%.2f)', $ratio['placed']), "\n";
?>
--EXPECT--
the same results: yes
alone returns before the work is done: yes
placed returns before the work is done: yes
