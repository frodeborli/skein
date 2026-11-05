--TEST--
placement at run time (libskein's planner, iree targets): a pipeline over a GPU and the CPU gives the reference results, warns once about layers on the CPU, plans again (with a hint) when an input outgrows the plan, reads a mapped table in place, replicas
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); if (getenv('SKEIN_IREE_NO_GPU')) die('skip no GPU tests under valgrind'); $g = false; foreach (Skein\iree\devices() as $d) if (in_array($d['kind'], ['cuda', 'vulkan']) && !str_contains($d['label'], 'llvmpipe')) $g = true; if (!$g) die('skip no GPU'); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
memory_limit=1G
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use function Skein\{matmul, take};

$gpu = null;
foreach (Skein\iree\devices() as $d) if (in_array($d['kind'], ['cuda', 'vulkan']) && !str_contains($d['label'], 'llvmpipe')) { $gpu = $d['name']; break; }
$errors = [];
set_error_handler(function ($no, $msg) use (&$errors) { $errors[] = ($no === E_WARNING ? 'warning: ' : 'notice: ') . $msg; return true; });

function weights(int $n, float $scale): Buffers\Tensor { $v = []; for ($i = 0; $i < $n; $i++) $v[] = (($i * 7) % 13 - 6) * $scale; return f32($v, [(int)sqrt($n), (int)sqrt($n)]); }
function chain(int $layers, int $dim): Graph
{
    $h = new Input('x', DType::Float32, [null, $dim]);
    for ($i = 0; $i < $layers; $i++) $h = Skein\tanh(matmul($h, weights($dim * $dim, 0.01 / ($i + 1)))) + 0.1;
    return new Graph(['y' => $h]);
}
$x = fn(int $n) => f32(array_map(fn($i) => ($i % 11) * 0.1 - 0.5, range(0, $n * 256 - 1)), [$n, 256]);

// 6 layers of 256 KB; the GPU may use 700 KB: two or three layers there, the rest on the CPU
$g = chain(6, 256);
$slowcpu = [$gpu => ['workspace_mb' => 0, 'bw_gbps' => 600, 'link_gbps' => 12, 'matmul_gflops' => ['f32' => 10000, 'f16' => 10000, 'i8' => 10000]], 'cpu' => ['bw_gbps' => 1, 'matmul_gflops' => ['f32' => 10, 'f16' => 10, 'i8' => 10]]];
$opts = ['devices' => [$gpu => '700K', 'cpu' => '4G'], 'dimensions' => ['n' => [1, 4, 8]], 'profile' => $slowcpu];
$plan = Skein\iree\placement($g, $opts);
echo count($plan['stages']), ' stages: ', implode(' > ', array_map(fn($s) => $s['device'], $plan['stages'])) === "$gpu > cpu" ? 'gpu > cpu' : 'other', "\n";
$gp = $g->withBackend('iree', $opts);
$ref = $g->withBackend('reference')->compute(['x' => $x(4)])[0];
$got = $gp->compute(['x' => $x(4)])[0];
var_dump(vals($got, 3) === vals($ref, 3));
$gp->compute(['x' => $x(4)]);
echo json_encode($errors === [] ? [] : array_map(fn($e) => substr($e, 0, 58), $errors)), "\n";   // one warning, not two

// the GPU alone does not hold it: the error says how short it is; with 'cpu' listed there is none
try { $g->withBackend('iree', ['devices' => [$gpu => '700K']] + $opts)->compute(['x' => $x(4)]); } catch (ValueError $e) { echo substr($e->getMessage(), 0, 45), "\n"; }

// no bounds: the first plan assumes 64 rows; 2000 rows do not fit the GPU's share of state any more: planned again, with a notice, and still right
$errors = [];
$g2 = chain(4, 256);
$o2 = ['devices' => [$gpu => '1500K', 'cpu' => '4G'], 'profile' => $slowcpu];
$gp2 = $g2->withBackend('iree', $o2);
$r1 = $gp2->compute(['x' => $x(5)])[0];
$e1 = count($errors);
$r2 = $gp2->compute(['x' => $x(2000)])[0];
var_dump(vals($r1, 3) === vals($g2->withBackend('reference')->compute(['x' => $x(5)])[0], 3));
var_dump(vals($r2, 3) === vals($g2->withBackend('reference')->compute(['x' => $x(2000)])[0], 3));
echo json_encode(array_values(array_filter($errors, fn($e) => str_starts_with($e, 'notice') ))) !== '[]' ? "notice given\n" : "no notice\n";
echo implode(' | ', array_map(fn($e) => substr($e, 0, 68), array_slice($errors, $e1))), "\n";

// a stage that fails on the GPU at run time: the GPU is left out, the model is placed again on the CPU, a warning says so, and the result is right
$errors = [];
putenv("SKEIN_IREE_FAIL_DEVICE=$gpu");
$g3 = chain(3, 256);
$o3 = ['devices' => [$gpu, 'cpu'], 'profile' => $slowcpu];
$gf = $g3->withBackend('iree', $o3);
$r = $gf->compute(['x' => $x(4)])[0];
putenv('SKEIN_IREE_FAIL_DEVICE');
var_dump(vals($r, 3) === vals($g3->withBackend('reference')->compute(['x' => $x(4)])[0], 3));
echo implode(' | ', array_map(fn($e) => substr($e, 0, 88), $errors)), "\n";

// a table of 128 MB read from a file (not 64-byte aligned, so a copy would be needed): with a placement only the selected rows are copied, the peak resident size does not grow;
// without one the whole table is copied
$path = '/tmp/buffers-iree-phpt-table.bin';
$bytes = 32768 * 1024 * 4;
Buffer::createFile($path, $bytes + 4);
$table = Buffer::fromFile($path, 4, $bytes, true, true)->view(DType::Float32, [32768, 1024]);
$ids = new Input('ids', DType::Int64, [null]);
$gt = new Graph(['y' => matmul(take($table, $ids, 0), weights(1024 * 1024, 0.0))]);
$peak = function () { preg_match('/VmHWM:\s+(\d+)/', file_get_contents('/proc/self/status'), $m); return (int)$m[1] * 1024; };
$gtp = $gt->withBackend('iree', ['devices' => [$gpu => '64M', 'cpu' => '4G'], 'profile' => [$gpu => ['workspace_mb' => 0]]]);   // caps of a few MB: no backend workspace to take out of them
$out = $gtp->compute(['ids' => i64([1], [1])])[0];
$before = $peak();
$out = $gtp->compute(['ids' => i64([5, 17000, 32767], [3])])[0];
var_dump(vals($out) === array_fill(0, 3, array_fill(0, 1024, 0)));
var_dump($peak() - $before < 16 * 1024 * 1024);
$gt->withBackend('iree', ['target' => 'cpu'])->compute(['ids' => i64([1], [1])]);
var_dump($peak() - $before > 100 * 1024 * 1024);
restore_error_handler();
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); @unlink('/tmp/buffers-iree-phpt-table.bin'); ?>
--EXPECT--
2 stages: gpu > cpu
bool(true)
["warning: Skein\\Graph::compute(): The placement could not p"]
The program does not fit the devices: weights
bool(true)
bool(true)
notice given
warning: Skein\Graph::compute(): The placement could not put the who | notice: Skein\Graph::compute(): The placement was planned again: an 
bool(true)
warning: Skein\Graph::compute(): A stage of the placement failed on iree:iree-cuda:0 (si
bool(true)
bool(true)
bool(true)
