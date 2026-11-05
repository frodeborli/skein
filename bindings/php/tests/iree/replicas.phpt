--TEST--
iree replicas: one plan per device, fibers with a waiter run on the least busy replica; all replicas give the same results
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); if (getenv('SKEIN_IREE_NO_GPU')) die('skip no GPU tests under valgrind'); $g = false; foreach (Skein\iree\devices() as $d) if (in_array($d['kind'], ['cuda', 'vulkan']) && !str_contains($d['label'], 'llvmpipe')) $g = true; if (!$g) die('skip no GPU'); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{matmul, set_waiter};

$gpu = null;
foreach (Skein\iree\devices() as $d) if (in_array($d['kind'], ['cuda', 'vulkan']) && !str_contains($d['label'], 'llvmpu')) { $gpu = $d['name']; break; }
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


set_waiter(function ($stream) { return Fiber::suspend($stream); });
$a = new Input('a', DType::Float32, [null, null]);
$p = $a;
for ($i = 0; $i < 8; $i++) $p = matmul($p, $a);
$g = new Graph(['p' => $p]);
$ref = $g->withBackend('reference');
$gr = $g->withBackend('iree', ['devices' => ['cpu', $gpu], 'placement' => 'replicate', 'async_min_ns' => 0]);
$m = fn($k) => F([0.5 + $k * 0.05, 0.1, 0.1, 0.5 + $k * 0.05], [2, 2]);
for ($i = 0; $i < 6; $i++) $gr->compute(['a' => $m(1)]);   // every replica is timed twice before it runs asynchronously
$seen = [];
$fns = [];
foreach (range(1, 8) as $k) $fns[] = function () use ($gr, $m, $k, &$seen) {
    $r = $gr->compute(['a' => $m($k)])[0];
    $seen[$r->buffer->device->name] = true;
    return vals(host($r), 3);
};
$res = run_fibers($fns);
$ok = true;
foreach ($res as $k => $v) $ok = $ok && $v === vals($ref->compute(['a' => $m($k + 1)])[0], 3);
var_dump($ok);
echo count($seen), " replicas ran\n";
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); ?>
--EXPECT--
bool(true)
2 replicas ran
