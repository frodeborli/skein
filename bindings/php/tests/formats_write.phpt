--TEST--
save() of tensors: .npy byte for byte as NumPy writes it (C order, a Fortran-order source written in C order); .npz stored and deflated; safetensors with metadata, the header in the order given and every tensor aligned to its element size; shards with an index; Expressions computed first; dtypes without a safetensors name (4-bit, block formats); 'format' for a path without the extension (regression: such a path was taken for a model directory); errors
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\Input;
use Skein\{Add, Cast, Mul, Quantized};

$src = __DIR__ . '/formats/t';
$d = sys_get_temp_dir() . '/skein-fmt-write-' . getmypid();
@mkdir($d);
$flat = function ($t) { if ($t instanceof Skein\Expression) $t = (new Skein\Graph(['v' => $t]))->compute([])[0]; $j = $t->ndim ? $t->jsonSerialize() : [$t->value]; $o = []; array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };

foreach (['f4', 'f2', 'i8', 'u1_scalar', 'bool', 'c8'] as $n) {
    Skein\save(Skein\load("$src/$n.npy"), "$d/$n.npy");
    echo "$n.npy: ", md5_file("$d/$n.npy") === md5_file("$src/$n.npy") ? 'the bytes NumPy wrote' : 'differs', "\n";
}
Skein\save(Skein\load("$src/f8_fortran.npy"), "$d/c.npy");
echo substr(file_get_contents("$d/c.npy"), 10, 58), ' ', $flat(Skein\load("$d/c.npy")->outputs['c']) === $flat(Skein\load("$src/f8_fortran.npy")->outputs['f8_fortran']) ? 'same values' : 'differ', "\n";
Skein\save(Skein\load("$src/i4_big_endian.npy"), "$d/le.npy");
echo substr(file_get_contents("$d/le.npy"), 10, 15), "\n";

$t = ['weight' => T(DType::Float32, [64, 64]), 'ids' => T(DType::Int32, [5], [1, 2, 3, 4, 5]), 'half' => T(DType::Float16, [3], [0.5, 1.5, -2])];
Skein\save($t, "$d/s.npz");
Skein\save($t, "$d/z.npz", ['compress' => true]);
foreach (['s', 'z'] as $k) {
    $g = Skein\load("$d/$k.npz");
    $ok = array_keys($g->outputs) === array_keys($t);
    foreach ($t as $n => $v) $ok = $ok && $flat($g->outputs[$n]) === $flat($v) && $g->outputs[$n]->dtype === $v->dtype;
    echo "$k.npz: ", $ok ? 'read back' : 'differs', "\n";
}
echo 'deflated smaller: ', filesize("$d/z.npz") < filesize("$d/s.npz") / 4 ? 'yes' : 'no', "\n";

/* safetensors: a Bool of 3 bytes first, then wider tensors: the data is ordered so that each starts at a multiple of its element size */
$x = new Input('x', DType::Float32, [2]);
$mix = ['flag' => T(DType::Bool, [3], [true, false, true]), 'w' => T(DType::Float32, [2, 2], [1, 2, 3, 4]), 'e' => new Mul(T(DType::Float64, [2], [1, 2]), 3.0), 'b' => new Cast(T(DType::Float32, [2], [1.5, -3]), DType::BFloat16)];
Skein\save($mix, "$d/m.safetensors", ['metadata' => ['format' => 'pt', 'who' => 'test']]);
$i = Skein\tensors_info("$d/m.safetensors");
echo json_encode(array_keys($i['tensors'])), ' ', json_encode(reset($i['metadata'])), "\n";
$al = true;
foreach ($i['tensors'] as $n => $r) $al = $al && $r['offset'] % (int)max(1, $r['length'] / max(1, array_product($r['shape']))) === 0;
echo 'aligned: ', $al ? 'yes' : 'no', ', e = ', json_encode($flat(Skein\load("$d/m.safetensors")->outputs['e'])), "\n";
try { Skein\save(['x' => new Add($x, 1.0)], "$d/bad.safetensors"); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }

/* dtypes safetensors has no name for, stored as bytes with libskein's entry in the metadata (regression: 4-bit dtypes were not restored, their bytes were too few for the shape) */
Skein\save(['u4' => Buffers\Buffer::fromString("\x21\x43")->view(DType::UInt4, [4]), 'q' => new Quantized(Buffers\Buffer::fromString(str_repeat("\x01", 40))->view(DType::UInt8, [40]), 'q4_1', [2, 32])], "$d/u.safetensors");
$i = Skein\tensors_info("$d/u.safetensors")['tensors'];
echo $i['u4']['dtype'], ' ', $i['q']['dtype'], json_encode($i['q']['shape']), ' ', json_encode(Skein\load("$d/u.safetensors")->outputs['u4']->getTensor()->jsonSerialize()), "\n";

/* shards of at most 20 kB: three files and the index */
$big = ['a' => T(DType::Float32, [64, 64]), 'b' => T(DType::Float32, [64, 32]), 'c' => T(DType::Float32, [64, 64], range(1, 4096)), 'd' => T(DType::Int64, [2], [7, 8])];
@mkdir("$d/sh");
Skein\save($big, "$d/sh/model.safetensors", ['max_shard_size' => '20kB']);
$files = array_map('basename', glob("$d/sh/*"));
echo json_encode($files), "\n";
$idx = json_decode(file_get_contents("$d/sh/model.safetensors.index.json"), true);
echo json_encode($idx['weight_map']), ' total_size ', $idx['metadata']['total_size'], "\n";
$g = Skein\load("$d/sh");
echo 'sharded read back: ', $flat($g->outputs['c']) === $flat($big['c']) && $flat($g->outputs['d']) === [7, 8] ? 'yes' : 'no', "\n";

/* regression: a path without .safetensors, as Checkpoint writes "<file>.tmp", with 'format' => 'safetensors' is one file (it was made a model directory) */
Skein\save(['w' => $big['d']], "$d/ck.tmp", ['format' => 'safetensors']);
echo 'ck.tmp: ', is_file("$d/ck.tmp") ? 'a file' : 'not a file', ', ', json_encode($flat(Skein\load("$d/ck.tmp")->outputs['w'])), "\n";
try { Skein\save(['w' => $big['d']], "$d/x.bin", ['format' => 'pickle']); } catch (Throwable $e) { echo get_class($e), ': ', str_replace($d, '<d>', $e->getMessage()), "\n"; }

$rm = function ($p) use (&$rm) { if (is_dir($p)) { foreach (glob("$p/*") as $f) $rm($f); rmdir($p); } else unlink($p); };
$rm($d);
?>
--EXPECT--
f4.npy: the bytes NumPy wrote
f2.npy: the bytes NumPy wrote
i8.npy: the bytes NumPy wrote
u1_scalar.npy: the bytes NumPy wrote
bool.npy: the bytes NumPy wrote
c8.npy: the bytes NumPy wrote
{'descr': '<f8', 'fortran_order': False, 'shape': (3, 4),  same values
{'descr': '<i4'
s.npz: read back
z.npz: read back
deflated smaller: yes
["flag","w","e","b"] {"format":"pt","who":"test"}
aligned: yes, e = [3,6]
ValueError: save(): the graph has inputs ('x' ...); tensor files hold values (save a model directory to keep a graph)
uint4 q4_1[2,32] [1,2,3,4]
["model-00001-of-00003.safetensors","model-00002-of-00003.safetensors","model-00003-of-00003.safetensors","model.safetensors.index.json"]
{"a":"model-00001-of-00003.safetensors","b":"model-00002-of-00003.safetensors","c":"model-00003-of-00003.safetensors","d":"model-00003-of-00003.safetensors"} total_size 40976
sharded read back: yes
ck.tmp: a file, [7,8]
ValueError: save(): the format 'pickle' is not one of npy, npz, safetensors, model
