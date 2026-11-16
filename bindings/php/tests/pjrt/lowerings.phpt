--TEST--
pjrt: the plain StableHLO lowerings that replaced the IREE-era workarounds and refusals equal the reference backend: C's pow at the special values (regression: the old emulation gave pow(-0, -3) = +inf, pow(-inf, 0.5) = NaN), integer pow (wraps; a negative exponent is an error), Bool as numbers, integer reductions (negative maxima, 64 bits), flip (unsigned, of a strided slice), matmul of mixed integer, unsigned and float dtypes, topk of unsigned and narrow integers (regression: Int8/Int16 on a long axis did not compile), with NaN, long axes, arange, wrapping float -> integer casts, shape_of, take and scatter_add along an empty axis (regression: did not compile)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input};
use function Skein\{slice, update_slice, add, sum, arange, reshape, full, take, scatter_add, pow, cast, matmul, flip, topk, max, prod, shape_of, concat};
function T($dt, $shape, $v) { $n = (int)array_product($shape); return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [$n])->convert($dt)->buffer->view($dt, $shape); }
function vals($t) { $t = $t->to(Buffers\CpuDevice::get()); $n = (int)array_product($t->shape->toArray()); return [$t->dtype->name . json_encode($t->shape->toArray()), $n ? array_values(unpack('e*', $t->convert(DType::Float64)->buffer->toString())) : []]; }
function same($a, $b, $tol) { if (is_nan($a) || is_nan($b)) return is_nan($a) && is_nan($b); if (is_infinite($a) || is_infinite($b)) return $a === $b; return abs($a - $b) <= $tol * \max(1, abs($b)); }
function check($name, $outs, $in, $tol = 0.0) {
  $g = new Graph($outs); $res = [];
  foreach (['reference', 'pjrt'] as $b) {
    try { $pb = new Skein\Project(backend: $b); $r = $pb->compute($g, array_intersect_key($in, $g->inputs)); $res[$b] = array_map('vals', $r);
      $on = array_unique(array_map(fn($p) => (string)$p['backend'], $pb->stats($g)['plans'])); if ($on != [$b]) $res[$b] = 'ran on ' . implode(',', $on); }
    catch (Throwable $e) { $res[$b] = get_class($e) . ': ' . $e->getMessage(); }
  }
  [$a, $p] = [$res['reference'], $res['pjrt']];
  if (is_string($a) || is_string($p)) { $ok = $a === $p; if (!$ok && is_string($a) && is_string($p) && explode(':', $a)[0] === explode(':', $p)[0]) $ok = 'error'; }
  else { $ok = count($a) == count($p); foreach ($a as $k => [$ty, $v]) { if ($p[$k][0] !== $ty) $ok = false; foreach ($v as $i => $x) if (!same($p[$k][1][$i], $x, $tol)) $ok = false; } }
  global $groups;
  [$grp] = explode(': ', $name);
  $groups[$grp] ??= [];
  if ($ok !== true && $ok !== 'error') $groups[$grp][] = substr($name, strlen($grp) + 2) . ' differs: reference ' . substr(json_encode($a, JSON_PARTIAL_OUTPUT_ON_ERROR), 0, 300) . ', pjrt ' . substr(json_encode($p, JSON_PARTIAL_OUTPUT_ON_ERROR), 0, 300);
}
$groups = [];
$A = fn($n, $dt, $s) => new Input($n, $dt, $s);
// pow, floats: C's pow at the special values
$bs = [-2, -0.0, 0.0, NAN, INF, -INF, 1, -1, 0.5, -0.5, 3]; $es = [3, -3, 0.5, 0, NAN, INF, -INF, -1, 2, -2, 1.5];
$bv = []; $ev = []; foreach ($bs as $x) foreach ($es as $y) { $bv[] = $x; $ev[] = $y; }
$n = count($bv);
foreach (['Float32', 'Float64', 'Float16', 'BFloat16'] as $d) { $dt = constant(DType::class . "::$d");
  check("pow of floats at special values: pow $d specials", [pow($A('a', $dt, [$n]), $A('b', $dt, [$n]))], ['a' => T($dt, [$n], $bv), 'b' => T($dt, [$n], $ev)], $d == 'Float64' ? 1e-15 : ($d == 'Float32' ? 1e-6 : 1e-2)); }
// integer pow, wrapping
foreach (['Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt32', 'UInt64'] as $d) { $dt = constant(DType::class . "::$d");
  $u = str_starts_with($d, 'U');
  check("pow of integers: pow $d", [pow($A('a', $dt, [8]), $A('b', $dt, [8]))], ['a' => T($dt, [8], $u ? [3, 2, 7, 5, 0, 1, 13, 255] : [3, -2, 7, 5, 0, -1, -13, 1]), 'b' => T($dt, [8], [2, 3, 20, 0, 0, 7, 33, 63])]); }
check("pow of integers: pow Int32 neg exp", [pow($A('a', DType::Int32, [3]), $A('b', DType::Int32, [3]))], ['a' => T(DType::Int32, [3], [1, -1, 2]), 'b' => T(DType::Int32, [3], [-1, 0, 1])]);
// Bool -> numbers, Bool in products
$Bo = $A('m', DType::Bool, [3, 4]);
$mv = T(DType::Bool, [3, 4], [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0]);
foreach (['Float32', 'Int32', 'Int8', 'UInt8', 'Int64', 'Float16'] as $d) check("Bool as numbers: cast Bool->$d", [cast($Bo, constant(DType::class . "::$d"))], ['m' => $mv]);
check("Bool as numbers: matmul cast(Bool) f32", [matmul(cast($Bo, DType::Float32), $A('w', DType::Float32, [4, 2]))], ['m' => $mv, 'w' => T(DType::Float32, [4, 2], [1, 2, 3, 4, 5, 6, 7, 8])]);
check("Bool as numbers: matmul cast(Bool) i32", [matmul(cast($Bo, DType::Int32), $A('w', DType::Int32, [4, 2]))], ['m' => $mv, 'w' => T(DType::Int32, [4, 2], [1, -2, 3, 4, 5, 6, -7, 8])]);
check("Bool as numbers: max Bool", [max($Bo, 1), max($Bo)], ['m' => $mv]);
check("Bool as numbers: sum Bool", [sum($Bo, 1), sum($Bo)], ['m' => $mv]);
// reductions of signed integers (negative maxima), 64-bit
foreach (['Int8', 'Int16', 'Int32', 'Int64'] as $d) { $dt = constant(DType::class . "::$d");
  $x = $A('x', $dt, [2, 5]); check("integer reductions: max $d negative", [max($x, 1), max($x)], ['x' => T($dt, [2, 5], [-5, -3, -9, -100, -7, -1, -2, -3, -4, -128])]); }
$x = $A('x', DType::Int64, [7]); check("integer reductions: sum/prod/max Int64 big", [sum($x), prod($x), max($x)], ['x' => T(DType::Int64, [7], [1 << 40, 3, -(1 << 50), 7, 11, 13, -1])]);
check("integer reductions: sum UInt32 wraps to UInt64", [sum($A('x', DType::UInt32, [4]))], ['x' => T(DType::UInt32, [4], [4000000000, 4000000000, 5, 6])]);
// flip of unsigned, flip of a strided slice
foreach (['UInt8', 'UInt16', 'UInt32', 'UInt64'] as $d) { $dt = constant(DType::class . "::$d"); check("flip: flip $d", [flip($A('x', $dt, [2, 3]), [1])], ['x' => T($dt, [2, 3], [1, 2, 3, 250, 0, 7])]); }
$X = $A('x', DType::Float32, [7, 6]); $xv = T(DType::Float32, [7, 6], range(0, 41));
check("flip: flip strided slice", [flip(slice($X, [[null, null, 2], [1, 6, 3]]), [0, 1]), flip(slice($X, [[6, 0, -3]]), 0)], ['x' => $xv]);
// matmul of operands of other dtypes than the result
check("matmul of mixed dtypes: matmul UInt8 x Int32", [matmul($A('a', DType::UInt8, [2, 3]), $A('b', DType::Int32, [3, 2]))], ['a' => T(DType::UInt8, [2, 3], [200, 255, 1, 128, 3, 9]), 'b' => T(DType::Int32, [3, 2], [1, -1, 2, 3, -4, 5])]);
check("matmul of mixed dtypes: matmul Int8 x Int16", [matmul($A('a', DType::Int8, [2, 3]), $A('b', DType::Int16, [3, 2]))], ['a' => T(DType::Int8, [2, 3], [-100, 127, 1, -128, 3, 9]), 'b' => T(DType::Int16, [3, 2], [1000, -1, 2, 3, -4, 5])]);
check("matmul of mixed dtypes: matmul UInt8 x Float32", [matmul($A('a', DType::UInt8, [2, 3]), $A('b', DType::Float32, [3, 2]), 'highest')], ['a' => T(DType::UInt8, [2, 3], [200, 255, 1, 128, 3, 9]), 'b' => T(DType::Float32, [3, 2], [1, -1, 2, 3, -4, 5])]);
check("matmul of mixed dtypes: matmul UInt16 batched x Int64", [matmul($A('a', DType::UInt16, [2, 2, 3]), $A('b', DType::Int64, [3, 2]))], ['a' => T(DType::UInt16, [2, 2, 3], [65535, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 40000]), 'b' => T(DType::Int64, [3, 2], [1, -1, 2, 3, -4, 5])]);
$bb = $A('b', DType::Float32, [2, 3, 2]); check("matmul of mixed dtypes: matmul vec x batched", [matmul($A('a', DType::Float32, [3]), $bb), matmul($bb, $A('c', DType::Float32, [2]))], ['a' => T(DType::Float32, [3], [1, 2, 3]), 'b' => T(DType::Float32, [2, 3, 2], range(1, 12)), 'c' => T(DType::Float32, [2], [1, -1])]);
// topk: unsigned, narrow integers, long axes (the reductions), NaN and ties
foreach (['UInt8', 'UInt16', 'UInt32', 'UInt64', 'Int8', 'Int16'] as $d) { $dt = constant(DType::class . "::$d");
  $v = []; for ($i = 0; $i < 600; $i++) $v[] = ($i * 37) % (str_starts_with($d, 'U') ? 251 : 120) - (str_starts_with($d, 'U') ? 0 : 60);
  foreach ([true, false] as $lg) { $t = topk($A('x', $dt, [2, 300]), 3, -1, $lg); check("topk: topk $d long k3 " . ($lg ? 'largest' : 'smallest'), $t, ['x' => T($dt, [2, 300], $v)]);
    $t = topk($A('x', $dt, [2, 300]), 40, -1, $lg); check("topk: topk $d long k40 " . ($lg ? 'largest' : 'smallest'), $t, ['x' => T($dt, [2, 300], $v)]);
    $t = topk($A('x', $dt, [300, 2]), 5, 0, $lg); check("topk: topk $d axis0 k5 " . ($lg ? 'largest' : 'smallest'), $t, ['x' => T($dt, [300, 2], $v)]); } }
foreach (['Float32', 'Float16', 'BFloat16', 'Float64'] as $d) { $dt = constant(DType::class . "::$d");
  $v = []; for ($i = 0; $i < 1000; $i++) $v[] = $i % 97 == 0 ? NAN : ($i % 13 == 0 ? -INF : (($i * 7919) % 50) / 4 - 6);
  foreach ([true, false] as $lg) { check("topk: topk $d nan long k4 " . ($lg ? 'largest' : 'smallest'), topk($A('x', $dt, [1000]), 4, -1, $lg), ['x' => T($dt, [1000], $v)]);
    check("topk: topk $d nan k20 " . ($lg ? 'largest' : 'smallest'), topk($A('x', $dt, [2, 500]), 20, 1, $lg), ['x' => T($dt, [2, 500], $v)]); } }
// arange in Int32 and Float32 (no 32-bit shortcut)
check("arange, casts, shape_of: arange", [arange(0, 10, 1, DType::Int32), arange(-5, 2000000000, 400000000, DType::Int32), arange(0, 40000000, 9999999, DType::Float32), arange(3, -4, -2, DType::Int64), arange(0.5, 3.0, 0.25, DType::Float32)], []);
// float -> integer casts wrap like the reference
$f = $A('f', DType::Float32, [5]); check("arange, casts, shape_of: cast Float32->ints wraps", [cast($f, DType::Int32), cast($f, DType::Int8), cast($f, DType::UInt8), cast($f, DType::Int64)], ['f' => T(DType::Float32, [5], [3e9, -3e9, 300.7, -129.5, 1e10])]);
// shape_of / dim of a 0-d value
$z = $A('z', DType::Float32, []);
check("arange, casts, shape_of: shape_of 0-d", [shape_of($z), shape_of($X)], ['z' => T(DType::Float32, [], [1]), 'x' => $xv]);
// take and scatter_add along an empty axis (regression: the gather of a slice of 1 from an axis of 0 did not compile)
$e = $A('e', DType::Float32, [0, 3]); $ev = Buffer::fromString('')->view(DType::Float32, [0, 3]); $ei = $A('n', DType::Int64, [0]);
check("empty axis: take, scatter_add", [take($e, $ei), scatter_add($e, $ei, take($e, $ei) + 1.0), take(Skein\permute_dims($e, [1, 0]), $ei, 1)], ['e' => $ev, 'n' => Buffer::fromString('')->view(DType::Int64, [0])]);
$ej = $A('j', DType::Int64, [2]);
check("empty axis: an index", [take($e, $ej)], ['e' => $ev, 'j' => T(DType::Int64, [2], [0, 1])]);
foreach ($groups as $g => $bad) echo $g, ': ', $bad ? implode('; ', $bad) : 'as the reference', "\n";
?>
--EXPECT--
pow of floats at special values: as the reference
pow of integers: as the reference
Bool as numbers: as the reference
integer reductions: as the reference
flip: as the reference
matmul of mixed dtypes: as the reference
topk: as the reference
arange, casts, shape_of: as the reference
empty axis: as the reference
