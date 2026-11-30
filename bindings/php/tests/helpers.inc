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

/** Values (nested arrays of numbers) equal within $rel of the larger magnitude: results whose op contract allows rounding differences
 * between backends (a device's division, exp, a sum's order). NaN equals NaN; integers and strings compare exactly */
function near($a, $b, float $rel = 1e-6, float $abs = 0.0): bool
{
    if (is_array($a) || is_array($b)) {
        if (!is_array($a) || !is_array($b) || count($a) !== count($b)) return false;
        foreach ($a as $k => $v) if (!array_key_exists($k, $b) || !near($v, $b[$k], $rel, $abs)) return false;
        return true;
    }
    if (is_float($a) || is_float($b)) {
        if (!is_numeric($a) || !is_numeric($b)) return false;
        if (is_nan((float)$a) || is_nan((float)$b)) return is_nan((float)$a) && is_nan((float)$b);
        if ($a == $b) return true;
        return abs($a - $b) <= $rel * max(abs($a), abs($b)) + $abs;
    }
    return $a === $b;
}

/** S() with the values at $sig significant digits: a result whose last digits are the backend's rounding (the device the default project picks) */
function SR($t, int $sig = 6): string
{
    if ($t instanceof Skein\Tensor) $t = $t->getTensor();
    $r = function ($x) use (&$r, $sig) { return is_array($x) ? array_map($r, $x) : (is_float($x) && is_finite($x) ? (float)sprintf("%.{$sig}g", $x) : $x); };
    return $t->dtype->name . json_encode(fx($r($t->jsonSerialize())), JSON_PRESERVE_ZERO_FRACTION);
}

/** S() of the reference backend's result $ref when $t is within $rel of it (a result of the default project's device, rounded its way within
 * the operation's contract), else both: the expectation stays the reference's exact values */
function SN($t, $ref, float $rel = 1e-5, float $abs = 0.0): string
{
    return near($t->toArray(), $ref->toArray(), $rel, $abs) && $t->dtype === $ref->dtype ? S($ref) : S($t) . ' (the reference: ' . S($ref) . ')';
}

/** E()'s text of an index out of range said as one sentence: the class is every backend's, the wording says where each found the index (the
 * reference backend before it reads, ggml in the graph or on the host, as take() where it decomposes scatter_add()) */
function OOR(string $m): string
{
    return preg_replace('/^ValueError: [a-z_]+\(\): [^\n]*(out of bounds for axis|out of range for an axis)[^\n]*$/', 'ValueError: an index out of range', $m);
}
