--TEST--
set_waiter(): a computation that was in flight at fork() is invalid in the child (an Error, never a wait forever); the parent is unaffected
--SKIPIF--
<?php
if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)');
if (!function_exists('pcntl_fork') || !function_exists('pcntl_exec') || !file_exists('/bin/true')) die('skip pcntl is needed');
?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{matmul, set_waiter};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }
$a = new Input('a', DType::Float32, [null, null]);
$p = $a;
for ($i = 0; $i < 20; $i++) $p = matmul($p, $a);
$g = (new Graph(['p' => $p]))->withBackend('onnxruntime', ['async_min_ns' => 0, 'threads' => 2]);
$m = F(array_fill(0, 256 * 256, 0.001), [256, 256]);
$g->compute(['a' => $m]);
set_waiter(fn($s) => Fiber::suspend($s));
$f = new Fiber(function () use ($g, $m) { return count($g->compute(['a' => $m])[0]->jsonSerialize()); });
$stream = $f->start();
$pid = pcntl_fork();
if ($pid === 0) {
    try { $f->resume(); echo "child: no error\n"; } catch (Error $e) { echo "child: ", $e->getMessage(), "\n"; }
    fflush(STDOUT);
    pcntl_exec('/bin/true');   // leave without destroying anything (ONNX Runtime's threads do not exist in the child: its sessions must not be destroyed)
}
pcntl_waitpid($pid, $status);
$r = [$stream]; $w = $e = null;
stream_select($r, $w, $e, 10);
$f->resume();
echo "parent: ", $f->getReturn(), "\n";
?>
--EXPECT--
child: This computation was started before fork() and is not valid in this process
parent: 256
