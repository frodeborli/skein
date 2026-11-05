--TEST--
set_waiter(): compute() inside fibers runs asynchronously; several fibers on one graph; disjoint regions of one buffer; a waiter that throws; a fiber destroyed while suspended; the threshold
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, mul, matmul, set_waiter};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

/** a tiny scheduler: the waiter suspends the fiber with its stream; stream_select() resumes the fibers whose stream is readable */
function run_fibers(array $fns): array
{
    $fibers = $streams = $results = [];
    foreach ($fns as $k => $fn) {
        $fibers[$k] = new Fiber($fn);
        $s = $fibers[$k]->start();
        if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); unset($fibers[$k]); } else $streams[$k] = $s;
    }
    while ($fibers) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
        foreach ($r as $k => $_) {
            $s = $fibers[$k]->resume();
            if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
        }
    }
    ksort($results);
    return $results;
}

$waits = 0;
set_waiter(function ($stream) use (&$waits) { $waits++; return Fiber::suspend($stream); });

$a = new Input('a', DType::Float32, [null, null]);
$p = $a;
for ($i = 0; $i < 6; $i++) $p = matmul($p, $a);
$g = (new Graph(['p' => $p, 's' => add($a, 1)]))->withBackend('iree', ['target' => 'cpu', 'async_min_ns' => 0]);
$ident = F(array_merge([1, 0], [0, 1]), [2, 2]);
$g->compute(['a' => $ident]); $g->compute(['a' => $ident]);   // the first runs of a graph are synchronous (they are timed)

// several fibers, one graph
$res = run_fibers(array_map(fn($k) => function () use ($g, $k) {
    $m = F([$k, 0, 0, $k], [2, 2]);
    return json_encode($g->compute(['a' => $m], 's')[0]->jsonSerialize());
}, range(1, 6)));
echo json_encode($res), ' ', $waits > 0 ? 'waited' : 'no waits', "\n";

// two fibers write disjoint halves of one buffer
$buf = Buffer::fromString(str_repeat("\0", 16));
$x = new Input('x', DType::Float32, [null]);
$h = (new Graph(['y' => add(mul($x, 2), 1)]))->withBackend('iree', ['target' => 'cpu', 'async_min_ns' => 0]);
$h->compute(['x' => F([1, 1], [2])]); $h->compute(['x' => F([1, 1], [2])]);
run_fibers([
    fn() => $h->computeInto(['y' => $buf->view(DType::Float32, [2], null, 0)], ['x' => F([1, 2], [2])]),
    fn() => $h->computeInto(['y' => $buf->view(DType::Float32, [2], null, 8)], ['x' => F([3, 4], [2])]),
]);
echo json_encode($buf->view(DType::Float32, [4])->jsonSerialize()), "\n";

// a waiter that throws: the computation is cancelled, the exception propagates, the graph still works
set_waiter(function ($stream) { throw new RuntimeException('waiter says no'); });
$f = new Fiber(function () use ($g, $ident) { try { $g->compute(['a' => $ident]); echo "no exception\n"; } catch (RuntimeException $e) { echo $e->getMessage(), "\n"; } });
$f->start();
set_waiter(null);
echo json_encode($g->compute(['a' => F([2, 0, 0, 2], [2, 2])], 's')[0]->jsonSerialize()), "\n";

// a fiber destroyed while it is suspended in a computation (and one left suspended at the end of the script)
set_waiter(function ($stream) { return Fiber::suspend($stream); });
$f = new Fiber(fn() => $g->compute(['a' => F([1, 0, 0, 1], [2, 2])]));
$f->start();   // (it suspends, unless the work was done before the fiber could wait: under valgrind it can be)
unset($f);
echo "destroyed\n";
$left = [];
for ($i = 0; $i < 3; $i++) { $left[$i] = new Fiber(fn() => $g->compute(['a' => F([1, 0, 0, 1], [2, 2])])); $left[$i]->start(); }

// the threshold: a graph that takes less than async_min_ns is computed synchronously
$tiny = (new Graph(['y' => add($x, 1)]))->withBackend('iree', ['target' => 'cpu', 'async_min_ns' => 3600 * 1000000000]);
$tiny->compute(['x' => F([1], [1])]); $tiny->compute(['x' => F([1], [1])]);
$before = $waits;
(new Fiber(fn() => $tiny->compute(['x' => F([1], [1])])))->start();
var_dump($waits === $before);
echo "end\n";
?>
--EXPECT--
["[[2,1],[1,2]]","[[3,1],[1,3]]","[[4,1],[1,4]]","[[5,1],[1,5]]","[[6,1],[1,6]]","[[7,1],[1,7]]"] waited
[3,5,7,9]
waiter says no
[[3,1],[1,3]]
destroyed
bool(true)
end
