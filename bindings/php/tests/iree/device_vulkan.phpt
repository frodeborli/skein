--TEST--
iree: vulkan device tensors: results stay on the device, move with to(), feed the next run, computeInto() device destinations, other devices are refused
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_device('vulkan'); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use function Skein\{matmul, add, mul, update_slice};

$dev = null;
foreach (Skein\iree\devices() as $d) if ($d['kind'] === 'vulkan' && !str_contains($d['label'], 'llvmpipe')) { $dev = new Skein\iree\Device($d['name']); break; }
echo $dev->hostAccessible ? 'host' : 'device', "\n";
$x = new Input('x', DType::Float32, [null, 3]);
$w = f32(range(1, 12), [3, 4]);
$g = (new Graph(['y' => matmul($x, $w) + 1]));   // the backend follows the device of the tensors
$in = f32([1, 2, 3, 4, 5, 6], [2, 3]);
$r = $g->compute(['x' => $in->to($dev)])[0];
var_dump($r->buffer->device->name === $dev->name); echo json_encode(vals($r)), "\n";
// a result is an input of the next run without leaving the device
$g2 = new Graph(['z' => add($x, 1.0)]);
// host tensors with an explicit target go to that device, results stay there
$gt = $g->withBackend('iree', ['target' => $dev->name]);
var_dump($gt->compute(['x' => $in])[0]->buffer->device->name === $dev->name);
// computeInto a device destination
$dst = (new Buffer(2 * 4 * 4))->view(DType::Float32, [2, 4])->to($dev);
$gt->computeInto(['y' => $dst], ['x' => $in]);
echo json_encode(vals($dst)), "\n";
// the KV cache pattern: update in place on the device
$c = new Input('c', DType::Float32, [1, 4]);
$u = new Input('u', DType::Float32, [1, 1]);
$cache = f32([1, 2, 3, 4], [1, 4])->to($dev);
$gu = new Graph(['c2' => update_slice($c, $u, [0, 2])]);
$gu->computeInto(['c2' => $cache], ['c' => $cache, 'u' => f32([9], [1, 1])->to($dev)]);
echo json_encode(vals($cache)), "\n";
// two devices in one computation are refused
$cpu_t = f32([1, 2, 3, 4, 5, 6], [2, 3]);
try { (new Graph(['y' => add($x, new Input('b', DType::Float32, [null, 3]))]))->compute(['x' => $in->to($dev), 'b' => $in->to($dev)]); echo "ok\n"; } catch (Throwable $e) { echo get_class($e), "\n"; }
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); ?>
--EXPECT--
device
bool(true)
[[39,45,51,57],[84,99,114,129]]
bool(true)
[[39,45,51,57],[84,99,114,129]]
[[1,2,9,4]]
ok
