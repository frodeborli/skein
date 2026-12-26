--TEST--
setup_async(): argument checks; the waiter is only used for backends that run asynchronously (not the reference backend) and for a run that compiles (compiler 4, item ii: a shape not compiled yet, in a fiber, compiles on libskein's compile thread while the fiber waits); compute() stays synchronous elsewhere
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\setup_async;
use Skein\{Add, Mul};

function T(array $v) { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, [count($v)]); }
$x = new Input('x', DType::Float32, [null]);
$g = new Graph(['y' => new Add(new Mul($x, 2), 1)]);
$p = new Skein\Project(backend: 'reference');   // (whatever plugins are loaded: the default project may pick an asynchronous backend)

try { setup_async('no_such_function'); } catch (TypeError $e) { echo "TypeError\n"; }
$calls = 0;
setup_async(function ($stream) use (&$calls) { $calls++; });   // (returns at once: compute() then waits for the job itself)

echo json_encode($p->compute($g, ['x' => T([1, 2])])[0]->jsonSerialize()), "\n";   // not in a fiber
$f = new Fiber(function () use ($g, $p) {
    return json_encode($p->compute($g, ['x' => T([3])])[0]->jsonSerialize());     // in a fiber: a new shape (the reference backend's plans are per shape) compiles on the compile thread
});
$f->start();
echo $f->getReturn(), "\n";
$dst = T([0, 0]);
(new Fiber(fn() => $p->computeInto($g, ['y' => $dst], ['x' => T([1, 2])])))->start();   // (in a fiber, a shape compiled before: synchronous, the reference backend has no run_async)
echo json_encode($dst->jsonSerialize()), "\n";
var_dump($calls);
\Skein\reset_async();
echo "ok\n";
?>
--EXPECT--
TypeError
[3,5]
[7]
[3,5]
int(1)
ok
