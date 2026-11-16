<?php
/**
 * Helpers of the library's own functions, not part of its API: they may change without notice. (PHP has no private functions; this namespace is
 * where they live.)
 */

namespace Skein\internal;

use Buffers\{DType, Tensor};
use Skein\{Expression, Input};
use function Skein\{iota, less, pad, slice, where};

/** the elements of a reduction: the product of the sizes of $axes (all axes if null), as an int when the shapes are known, else as a 0-d Int64 Expression */
function reduced_count(Tensor|Expression $x, int|array|null $axis): int|Expression
{
    $nd = $x->ndim;
    $axes = $axis === null ? ($nd ? range(0, $nd - 1) : []) : (array)$axis;   // (range(0, -1) is [0, -1])
    $n = 1;
    foreach ($axes as $a) {
        $d = $x->shape[$a < 0 ? $a + $nd : $a];
        $n = $n * $d;
    }
    return $n;
}

/** Inputs standing for the values of $like (Tensors or Expressions of known shape), under the same keys */
function stand_ins(string $prefix, array $like): array
{
    $r = [];
    foreach ($like as $k => $v) $r[$k] = new Input($prefix . count($r), $v->dtype, $v->shape->toArray());
    return $r;
}

function scan_shifted(callable $op, Tensor|Expression $x, int $axis): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $n = $x->shape[$ax];
    if (!is_int($n)) throw new \ValueError('a cumulative operation needs the length of its axis');
    for ($k = 1; $k < $n; $k *= 2) {
        $r = array_fill(0, $nd, [null, null]);
        $r[$ax] = [0, $n - $k];
        $w = array_fill(0, $nd, [0, 0]);
        $w[$ax] = [$k, 0];
        $x = where(less(iota($nd, $ax, $n, DType::Int32), $k), $x, $op($x, pad(slice($x, $r), $w, 0)));
    }
    return $x + 0;
}

/** a project that runs on the reference backend (small host-side computations of the library: a cast of a row, a table's statistics) */
function reference(): \Skein\Project
{
    static $p = null;
    return $p ??= new \Skein\Project(backend: 'reference');
}
