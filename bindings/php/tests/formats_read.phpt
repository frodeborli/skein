--TEST--
load() of tensor files written by NumPy and the safetensors library (tools/formats/make_tensor_fixtures.py): .npy (C and Fortran order, big-endian, 0-d, Bool, Complex64), .npz (stored and deflated), safetensors (BFloat16, Float8, Bool, metadata) and a sharded checkpoint by its directory and by its index: every dtype, shape and value as NumPy wrote it; tensors_info() without reading; errors
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\Cast;

$dir = __DIR__ . '/formats/t';
$exp = json_decode(file_get_contents("$dir/expected.json"), true);
$names = ['float32' => 'Float32', 'float16' => 'Float16', 'float64' => 'Float64', 'int64' => 'Int64', 'int32' => 'Int32', 'uint8' => 'UInt8', 'bool' => 'Bool',
          'complex64' => 'Complex64', '>i4' => 'Int32', 'bfloat16' => 'BFloat16', 'float8_e4m3fn' => 'Float8E4M3FN'];

function values($t): array
{
    if ($t instanceof Skein\Expression) $t = (new Skein\Graph(['v' => $t]))->compute([])[0];
    if ($t->dtype === DType::Complex64) {
        $o = [];
        foreach (range(0, $t->shape[0] - 1) as $i) $o[] = $t[$i];   /* [re, im] */
        return $o;
    }
    $j = $t->ndim === 0 ? [$t->value] : (new Skein\Graph(['v' => new Cast($t, DType::Float64)]))->compute([])[0]->jsonSerialize();
    $o = [];
    array_walk_recursive($j, function ($x) use (&$o) { $o[] = is_bool($x) ? (float)$x : (float)$x; });
    return $o;
}

$bad = [];
$n = 0;
foreach ($exp as $file => $tensors) {
    $paths = $file === 'sharded' ? ["$dir/sharded", "$dir/sharded/model.safetensors.index.json"] : ["$dir/$file"];
    foreach ($paths as $p) {
        $g = Skein\load($p);
        if (array_keys($g->outputs) != array_keys($tensors) && count(array_diff(array_keys($tensors), array_keys($g->outputs)))) $bad[] = "$p: names " . implode(',', array_keys($g->outputs));
        foreach ($tensors as $name => $e) {
            $t = $g->outputs[$name] ?? null;
            if (!$t) { $bad[] = "$p: no $name"; continue; }
            $n++;
            $dt = $t->dtype->name;
            if ($dt !== $names[$e['dtype']]) $bad[] = "$p $name: dtype $dt, NumPy's {$e['dtype']}";
            $shape = $t->shape->toArray();
            if ($shape !== $e['shape']) $bad[] = "$p $name: shape " . json_encode($shape);
            $v = values($t);
            if ($v != $e['data']) $bad[] = "$p $name: values " . json_encode(array_slice($v, 0, 4)) . ' expected ' . json_encode(array_slice($e['data'], 0, 4));
        }
    }
}
echo "$n tensors: ", $bad ? implode("\n", $bad) : 'all as NumPy and safetensors wrote them', "\n";

/* mapped: a stored tensor is a read-only view of the file */
$w = Skein\load("$dir/mixed.safetensors")->outputs['bf16'];
var_dump($w instanceof Skein\Tensor, $w->getTensor()->buffer->isWritable());

$i = Skein\tensors_info("$dir/mixed.safetensors");
echo $i['format'], ' ', json_encode(reset($i['metadata'])), ' ', json_encode(array_intersect_key($i['tensors']['f8'], ['layout' => 1, 'shape' => 1, 'dtype' => 1, 'length' => 1])), "\n";
$i = Skein\tensors_info("$dir/deflated.npz");
echo $i['format'], ' ', count($i['tensors']), ' ', json_encode($i['tensors']['zeros']['shape']), "\n";
echo json_encode(array_keys(Skein\tensors_info("$dir/sharded")['tensors'])), "\n";
echo json_encode(array_keys(Skein\load("$dir/stored.npz", ['names' => ['ids']])->outputs)), "\n";

foreach (["$dir/nope.npy", __FILE__, "$dir/expected.json"] as $p) {
    try { Skein\load($p); echo "loaded $p\n"; } catch (Throwable $e) { echo get_class($e), ': ', str_replace($dir, '<dir>', str_replace(__FILE__, '<this>', $e->getMessage())), "\n"; }
}
try { Skein\load("$dir/stored.npz", ['names' => ['nothing']]); } catch (Throwable $e) { echo get_class($e), ': ', str_replace($dir, '<dir>', $e->getMessage()), "\n"; }
?>
--EXPECT--
24 tensors: all as NumPy and safetensors wrote them
bool(true)
bool(false)
safetensors {"format":"pt","note":"fixture"} {"layout":"dense","shape":[4],"dtype":"float8_e4m3fn","length":4}
npz 3 [64,64]
["model.embed.weight","lm_head.weight","model.norm.weight"]
["ids"]
RuntimeException: load(): no such file or directory: '<dir>/nope.npy'
RuntimeException: load(): '<this>' is not a tensor file (.npy, .npz or safetensors)
RuntimeException: load(): '<dir>/expected.json' is not a tensor file (.npy, .npz or safetensors)
ValueError: No tensor 'nothing' in '<dir>/stored.npz'
