--TEST--
iree: compile() writes a module, load() runs it with the runtime alone, and composes with primitives
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{matmul, add};

$x = new Input('x', DType::Float32, [null, 3]);
$w = f32(range(1, 12), [3, 4]);
$l = matmul($x, $w) + 1;
$path = tempnam(sys_get_temp_dir(), 'biree') . '.mod';
Skein\iree\compile(new Graph(['logits' => $l]), $path, 'cpu');
$m = Skein\iree\load($path);
echo json_encode(array_keys($m->inputs)), json_encode(array_keys($m->outputs)), "\n";
$in = ['x' => f32([1, 2, 3, 4, 5, 6], [2, 3])];
echo json_encode(vals($m->withBackend('iree', ['target' => 'cpu'])->compute($in)[0])), "\n";
$top = new Graph(['z' => add($m->outputs['logits'], 1000.0)]);
echo json_encode(vals($top->withBackend('iree', ['target' => 'cpu'])->compute($in)[0])), "\n";
try { $m->withBackend('reference')->compute($in); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
file_put_contents($path, 'not a module');
try { Skein\iree\load($path); } catch (RuntimeException $e) { echo $e->getMessage() === "$path is not a compiled module of the iree backend" ? "bad file\n" : $e->getMessage() . "\n"; }
unlink($path);
try { Skein\iree\compile(new Graph(['y' => $l]), '/tmp/x.mod', 'quantum'); } catch (ValueError $e) { echo str_contains($e->getMessage(), 'Argument #3 ($target) must be cpu, cuda, vulkan, hip or metal') ? "bad target\n" : $e->getMessage() . "\n"; }
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); ?>
--EXPECT--
["x"]["logits"]
[[39,45,51,57],[84,99,114,129]]
[[1039,1045,1051,1057],[1084,1099,1114,1129]]
Backend 'reference' cannot run this graph: it contains 'iree_module', an external node that only a backend that claims it can run
bad file
bad target
