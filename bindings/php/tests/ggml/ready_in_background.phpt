--TEST--
ggml (compiler 4): Project::readyInBackground() (sk_graph_ready_async) compiles a graph and makes its runs of these inputs and destinations ready on libskein's compile thread (the backend's ready hook: the plan of a bounded graph's count; on ggml-cuda the runs that capture its CUDA graph). The Compiling ends, and the graph's runs at that count then give the right values; the destinations must be tensors
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Add, Graph, Input, Mul, Project};
$g = (new Graph(['y' => new Add(new Mul(new Input('x', DType::Float32, [1, 'tokens']), 2.0), 1.0)]))->withDimensions(['tokens' => 64]);
$x = fn(int $n) => Buffer::fromString(pack('g*', ...range(1, $n)))->view(DType::Float32, [1, $n]);
$y = fn(int $n) => (new Buffer(4 * $n))->view(DType::Float32, [1, $n]);
foreach (Skein\backends()['ggml'] as $dev) {
    if (str_starts_with($dev, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $ok = true;
    foreach ([16, 5, 64] as $n) {
        $c = $p->readyInBackground($g, ['y' => $y($n)], ['x' => $x($n)]);
        $c->wait();
        $ok = $ok && $c->done();
        $out = $y($n);
        $p->computeInto($g, ['y' => $out], ['x' => $x($n)]);
        $ok = $ok && $out->toArray() == [array_map(fn($i) => 2.0 * $i + 1.0, range(1, $n))];
    }
    echo explode(':', $dev)[0], ": ", $ok ? 'ready, then the right values' : 'wrong', "\n";
    try { $p->readyInBackground($g, ['y' => 3], ['x' => $x(4)]); echo "no error\n"; }
    catch (TypeError $e) { echo "a destination that is not a tensor: TypeError\n"; }
}
?>
--EXPECTREGEX--
(ggml-[a-z]+: ready, then the right values\na destination that is not a tensor: TypeError\n?)+
