<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};

/** A tensor of the given dtype and shape holding $flat (C order). Not for packed dtypes. */
function T(DType $dt, array $shape, array $flat = []): Tensor
{
    $n = array_product($shape);
    $buf = new Buffer(max(1, $n) * $dt->byteSize());
    $v = $buf->view($dt, $shape);
    if (!$flat) return $v;
    if (!$shape) {
        $v->value = $flat[0];
        return $v;
    }
    $idx = array_fill(0, count($shape), 0);
    for ($k = 0; $k < $n; $k++) {
        $x = $v;
        for ($d = 0; $d < count($idx) - 1; $d++) $x = $x[$idx[$d]];
        $x[$idx[count($idx) - 1]] = $flat[$k];
        for ($d = count($idx) - 1; $d >= 0; $d--) {
            if (++$idx[$d] < $shape[$d]) break;
            $idx[$d] = 0;
        }
    }
    return $v;
}

function fx($x) {
    if (is_array($x)) return array_map('fx', $x);
    if (is_float($x) && !is_finite($x)) return is_nan($x) ? 'NaN' : ($x > 0 ? 'Inf' : '-Inf');
    return $x;
}

/** "Float32[[1.0,2.0]]" */
function S($t): string
{
    if ($t instanceof Skein\Tensor) $t = $t->getTensor();   /* (fixed numbers: what it holds) */
    return $t->dtype->name . json_encode(fx($t->jsonSerialize()), JSON_PRESERVE_ZERO_FRACTION);
}

/** Computes an Expression (or passes a Tensor through) and shows it */
function C($e, array $in = []): string
{
    return S($e instanceof Skein\Expression ? $e->compute($in) : $e);
}

/** "TypeError: message" or the result of $f */
function E(callable $f): string
{
    try {
        $r = $f();
        return $r instanceof Tensor ? S($r) : (is_object($r) ? get_debug_type($r) : json_encode($r));
    } catch (Throwable $t) {
        return get_class($t) . ': ' . $t->getMessage();
    }
}

function shape(Buffers\TensorAggregate $x): string
{
    $o = [];
    foreach ($x->getShape() as $d) $o[] = is_int($d) ? $d : "?";
    return '[' . implode(',', $o) . ']';
}
