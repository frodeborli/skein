--TEST--
set_waiter(): a computation cancelled by its waiter really stops early; a fiber destroyed mid-run too
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{matmul, set_waiter};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }
$vg = getenv('USE_ZEND_ALLOC') === '0';   // under valgrind everything is slow and serialised: small matrices, and the timings are not checked
$n = $vg ? 32 : 512;
$a = new Input('a', DType::Float32, [null, null]);
$p = $a;
for ($i = 0; $i < 40; $i++) $p = matmul($p, $a);
$g = (new Graph(['p' => $p]))->withBackend('onnxruntime', ['async_min_ns' => 0, 'threads' => 2]);
$m = F(array_fill(0, $n * $n, 0.001), [$n, $n]);
$t = hrtime(true); $g->compute(['a' => $m]); $full = (hrtime(true) - $t) / 1e6;   // synchronous (the first run)
$t = hrtime(true); $g->compute(['a' => $m]); $full = min($full, (hrtime(true) - $t) / 1e6);

set_waiter(function ($stream) { throw new RuntimeException('stop'); });
$t = hrtime(true);
$f = new Fiber(function () use ($g, $m) { try { $g->compute(['a' => $m]); } catch (RuntimeException $e) { echo "cancelled\n"; } });
$f->start();
$cancelled = (hrtime(true) - $t) / 1e6;
var_dump($vg || $cancelled < $full * 0.5);

set_waiter(fn($s) => Fiber::suspend($s));
$t = hrtime(true);
$f = new Fiber(fn() => $g->compute(['a' => $m]));
$f->start();
$f = null;   // destroyed while suspended: cancelled, waited for, released
$destroyed = (hrtime(true) - $t) / 1e6;
var_dump($vg || $destroyed < $full * 0.5);
set_waiter(null);
echo json_encode(count($g->compute(['a' => $m])[0]->jsonSerialize()) === $n ? 512 : 0), "\n";
?>
--EXPECT--
cancelled
bool(true)
bool(true)
512
