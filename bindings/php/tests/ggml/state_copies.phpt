--TEST--
ggml: contiguous copies of a transposed [n, 1] column, of a product and of an input; a state updated in place whose old value a result reads through such a copy (round 84): every step as the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Contiguous, Mul, Permute};
$x = new Input('x', DType::Float32, [6, 1]);
$s = new Input('s', DType::Float32, [6, 1]);
$g = new Graph([
    'a' => new Add(new Contiguous(new Permute(new Mul($x, 2.0), [1, 0])), 1.0),   /* a view of the product */
    'b' => new Contiguous(new Permute($x, [1, 0])),                               /* a result: its own memory */
    'old' => new Mul(new Contiguous(new Permute($s, [1, 0])), 3.0),               /* read from the old state */
    's' => new Contiguous(new Add($s, $x)),                                       /* the new state, into the old one's memory */
]);
$flat = fn($t) => array_values(unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString()));
$bad = [];
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $d = new Skein\ggml\Device($dev);
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $sref = Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [6, 1]);
    $sdev = $sref->to($d);
    $into = ['a' => (new Buffer(24))->view(DType::Float32, [1, 6])->to($d), 'b' => (new Buffer(24))->view(DType::Float32, [1, 6]), 'old' => (new Buffer(24))->view(DType::Float32, [1, 6])->to($d), 's' => $sdev];
    for ($step = 0; $step < 4; $step++) {
        $in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => $i * 0.5 + $step, range(0, 5))))->view(DType::Float32, [6, 1])];
        $want = (new Project(backend: 'reference'))->compute($g, $in + ['s' => $sref]);
        $p->computeInto($g, $into, $in + ['s' => $sdev]);
        foreach (['a', 'b', 'old', 's'] as $k => $n) if ($flat($into[$n]) !== $flat($want[$k])) { $bad[] = "$dev step $step $n: " . json_encode($flat($into[$n])) . ' for ' . json_encode($flat($want[$k])); break 2; }
        $sref = $want[3];
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "done\n";
?>
--EXPECT--
done
