--TEST--
session_dir: weights that are mapped files are given to onnxruntime as files (a session directory with the model and links), with and without the saved optimized graph; weights stored once per cache, least recently used directories evicted under the cap; results equal the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{matmul, cast};

$dir = sys_get_temp_dir() . '/bonnx-sd-' . getmypid();
mkdir($dir);
$K = 512; $N = 700;   // 1.4 MB of weights: above the size at which constants are external
mt_srand(3);
$w = []; for ($i = 0; $i < $K * $N; $i++) $w[] = mt_rand(-100, 100) / 100.0;
file_put_contents("$dir/w.bin", 'header..' . pack('g*', ...$w));
$W = Buffer::fromFile("$dir/w.bin", 8, 4 * $K * $N)->view(DType::Float32, [$K, $N]);
$x = new Input('x', DType::Float32, [1, $K]);
$g = new Graph(['y' => matmul($x, $W)]);
$xv = []; for ($i = 0; $i < $K; $i++) $xv[] = sin($i);
$xt = Buffer::fromString(pack('g*', ...$xv))->view(DType::Float32, [1, $K]);
$ref = unpack('g*', Skein\contiguous($g->withBackend('reference')->compute(['x' => $xt])[0])->compute()->buffer->toString());
foreach ([['session_dir' => "$dir/s"], ['session_dir' => "$dir/s"], ['session_dir' => "$dir/o", 'optimized_cache' => true], ['session_dir' => "$dir/o", 'optimized_cache' => true]] as $i => $opts) {
    $y = $g->withBackend('onnxruntime', $opts)->compute(['x' => $xt])[0];
    $got = unpack('g*', Skein\contiguous($y)->compute()->buffer->toString());
    $m = 0.0; foreach ($ref as $j => $v) $m = max($m, abs($v - $got[$j]));
    echo "run $i: ", $m < 1e-3 ? 'ok' : "max diff $m", "\n";
}
$s = glob("$dir/s/*/model.onnx"); $o = glob("$dir/o/*/opt/optimized.onnx");
echo count($s), ' session directory, ', is_file(glob("$dir/s/*/ready")[0]) ? 'ready' : 'not ready', ', ', count(glob("$dir/s/*/f0")), " link\n";
echo count($o), " optimized graph\n";
// another variant in the same cache shares the weights (one blob, linked from both directories)
Skein\contiguous($g->withBackend('onnxruntime', ['session_dir' => "$dir/s", 'threads' => 1])->compute(['x' => $xt])[0])->compute();
$f = glob("$dir/s/*/f0");
echo count($f), ' directories, ', fileinode($f[0]) === fileinode($f[1]) ? 'one copy' : 'two copies', ' of the weights, ', count(glob("$dir/s/blobs/*-*")), " blob\n";
// the cap: directories not used for an hour are evicted while the cache is too large; the blob stays while a directory links it
foreach (glob("$dir/s/*/ready") as $r) touch($r, time() - 3600);
Skein\contiguous($g->withBackend('onnxruntime', ['session_dir' => "$dir/s", 'threads' => 2, 'session_cache_max' => 1])->compute(['x' => $xt])[0])->compute();
echo count(glob("$dir/s/*/f0")), ' directory after the cap, ', count(glob("$dir/s/blobs/*-*")), " blob\n";
exec('rm -rf ' . escapeshellarg($dir));
?>
--EXPECT--
run 0: ok
run 1: ok
run 2: ok
run 3: ok
1 session directory, ready, 1 link
1 optimized graph
2 directories, one copy of the weights, 1 blob
1 directory after the cap, 1 blob
