--TEST--
Operators on Expressions: every operator in both positions and as compound assignment, with a Tensor, a PHP scalar and a userland TensorAggregate; the values, dtypes and errors are ext-buffers' (its eager result is the oracle)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
error_reporting(E_ALL & ~E_DEPRECATED);   /* (PHP converts a float on the left of % to int first, with a deprecation, before an operand is asked) */
use Buffers\{DType, Tensor, Shape, TensorAggregate};
use Skein\Input;

/* a TensorAggregate of PHP: no arithmetic of its own; Skein reads getDType()/getShape() when building, getTensor() at each compute */
final class Sensor implements TensorAggregate
{
    public int $reads = 0;
    public function __construct(private Tensor $t) {}
    public function getTensor(): Tensor { $this->reads++; return $this->t; }
    public function getDType(): ?DType { return $this->t->dtype; }
    public function getShape(): Shape { return $this->t->shape; }
}

$bin = [
    '+' => fn($a, $b) => $a + $b, '-' => fn($a, $b) => $a - $b, '*' => fn($a, $b) => $a * $b, '/' => fn($a, $b) => $a / $b,
    '%' => fn($a, $b) => $a % $b, '**' => fn($a, $b) => $a ** $b, '<<' => fn($a, $b) => $a << $b, '>>' => fn($a, $b) => $a >> $b,
    '&' => fn($a, $b) => $a & $b, '|' => fn($a, $b) => $a | $b, '^' => fn($a, $b) => $a ^ $b,
];
$compound = [
    '+' => function ($a, $b) { $a += $b; return $a; }, '-' => function ($a, $b) { $a -= $b; return $a; }, '*' => function ($a, $b) { $a *= $b; return $a; },
    '/' => function ($a, $b) { $a /= $b; return $a; }, '%' => function ($a, $b) { $a %= $b; return $a; }, '**' => function ($a, $b) { $a **= $b; return $a; },
    '<<' => function ($a, $b) { $a <<= $b; return $a; }, '>>' => function ($a, $b) { $a >>= $b; return $a; }, '&' => function ($a, $b) { $a &= $b; return $a; },
    '|' => function ($a, $b) { $a |= $b; return $a; }, '^' => function ($a, $b) { $a ^= $b; return $a; },
];

/* Skein's result (computed with x = $xv) against ext-buffers' eager one: equal values, dtype and errors */
$bad = 0;
$check = function (string $what, callable $skein, callable $eager, array $in) use (&$bad) {
    $sv = $ev = null;
    $s = E(function () use ($skein, $in, &$sv) { $r = $skein(); return $sv = $r instanceof Skein\Expression ? $r->compute($in) : $r; });
    $e = E(function () use ($eager, &$ev) { return $ev = $eager(); });
    /* (floats: within the rounding of a device the default project picks, a GPU's division one ulp off; dtypes, shapes, integers and errors exactly) */
    $rel = ['Float32' => 1e-6, 'Float16' => 1e-3, 'BFloat16' => 8e-3][$sv?->dtype->name ?? ''] ?? null;
    $close = $rel && $sv instanceof Buffers\Tensor && $ev instanceof Buffers\Tensor && $sv->dtype === $ev->dtype && $sv->shape->toArray() === $ev->shape->toArray() && near($sv->toArray(), $ev->toArray(), $rel);
    if ($s !== $e && !$close) { $bad++; echo "$what\n  skein: $s\n  eager: $e\n"; }
};

$sets = [
    'Int32' => [T(DType::Int32, [3], [7, -7, 9]), T(DType::Int32, [3], [2, 3, 1]), 2, T(DType::Int32, [3], [5, -2, 3])],
    'Float32' => [T(DType::Float32, [3], [7.5, -7.25, 9]), T(DType::Float32, [3], [2, -3, 0.5]), 1.5, T(DType::Float32, [3], [0.5, -2, 3])],
    'UInt8' => [T(DType::UInt8, [3], [200, 7, 9]), T(DType::UInt8, [3], [2, 3, 1]), 3, T(DType::UInt8, [3], [5, 2, 3])],
    'Int8/Int16' => [T(DType::Int8, [3], [100, -7, 9]), T(DType::Int16, [3], [2, 3, 1]), 1, T(DType::Int16, [3], [5, 2, 3])],
    'Bool' => [T(DType::Bool, [3], [true, false, true]), T(DType::Bool, [3], [true, true, false]), true, T(DType::Bool, [3], [false, true, true])],
    'Float16/Int32' => [T(DType::Float16, [3], [1.5, -2, 3]), T(DType::Int32, [3], [2, 3, 1]), 2, T(DType::Int32, [3], [5, -2, 3])],
    'zero divisors' => [T(DType::Int32, [3], [7, -7, 9]), T(DType::Int32, [3], [2, 0, 1]), 0, T(DType::Int32, [3], [0, 1, 1])],
    'negative counts' => [T(DType::Int32, [3], [7, -7, 9]), T(DType::Int32, [3], [-1, 3, 1]), -2, T(DType::Int32, [3], [1, -2, 3])],
];
$n = 0;
foreach ($sets as $set => [$xv, $t, $k, $av]) {
    $x = new Input('x', $xv->dtype, $xv->shape->toArray());
    $agg = new Sensor($av);
    foreach ($bin as $op => $f) {
        foreach (['Tensor' => [$t, $t], 'scalar' => [$k, $k], 'aggregate' => [$agg, $av]] as $form => [$o, $ov]) {
            $in = ['x' => $xv];
            $check("$set: x $op $form", fn() => $f($x, $o), fn() => $f($xv, $ov), $in);
            /* (PHP asks the right operand only for + - * / **: for % << >> & | ^ it converts a left operand without arithmetic of its own to int
             * first, which a PHP class cannot be: PHP's TypeError, below) */
            if ($form !== 'aggregate' || in_array($op, ['+', '-', '*', '/', '**'], true)) $check("$set: $form $op x", fn() => $f($o, $x), fn() => $f($ov, $xv), $in);
            $check("$set: x $op= $form", fn() => $compound[$op]($x, $o), fn() => $compound[$op]($xv, $ov), $in);
            if ($form !== 'scalar' && ($form !== 'aggregate' || in_array($op, ['+', '-', '*', '/', '**'], true))) $check("$set: $form $op= x", fn() => $compound[$op]($o, $x), fn() => $compound[$op]($ov, $xv), $in);
            $n += $form === 'scalar' ? 3 : 4;
            if ($form === 'aggregate' && !in_array($op, ['+', '-', '*', '/', '**'], true)) $n -= 2;
        }
    }
    foreach (['-x' => fn($v) => -$v, '~x' => fn($v) => ~$v, '+x' => fn($v) => +$v] as $what => $f) { $check("$set: $what", fn() => $f($x), fn() => $f($xv), ['x' => $xv]); $n++; }
}
echo "$n cases, $bad differ from ext-buffers\n";

// the kinds of results: an operation of Skein whenever an Expression takes part
$x = new Input('x', DType::Int32, [3]);
$t = T(DType::Int32, [3], [1, 2, 3]);
$s = new Sensor(T(DType::Int32, [3], [1, 2, 3]));
echo implode(' ', array_map('get_debug_type', [$x + $t, $t + $x, $x + 1, 1 - $x, $x % $s, $s - $x, $x << 1, ~$x, -$x, $x * -1, $x * 2, $t + $t])), "\n";
// PHP's % is Fmod (the sign of the dividend); Remainder is floor's
echo C($x % 3, ['x' => T(DType::Int32, [3], [-7, 7, -8])]), ' ', C(new Skein\Remainder($x, 3), ['x' => T(DType::Int32, [3], [-7, 7, -8])]), "\n";
// the aggregate's getTensor() runs at every compute, never while building
$s->reads = 0;
$e = $x + $s;
echo $s->reads, ' ';
$e->compute(['x' => $t]); $e->compute(['x' => $t]);
echo $s->reads, "\n";
// an operator that throws leaves the variable of a compound assignment unchanged
$v = $x;
echo E(function () use (&$v) { $v += T(DType::Float32, [4]); }), ' ', $v === $x ? 'unchanged' : 'changed', "\n";
$v = T(DType::UInt8, [1], [1]);
$w = $v;
echo E(function () use (&$v, $x) { $v -= -1; }), ' ', $v === $w ? 'unchanged' : 'changed', "\n";
// operands that are not tensors: PHP's TypeError (a PHP array: the hint)
foreach ([fn() => $s % $x, fn() => $x + 'a', fn() => $x + null, fn() => $x + new stdClass, fn() => $x + [1, 2], fn() => [1, 2] * $x, fn() => $x . 'a', function () use ($x) { $y = $x; $y++; return $y; }] as $f) echo E($f), "\n";
// dtypes without a common one, operators a dtype does not take: TypeError at the line that builds
foreach ([fn() => new Input('a', DType::Float16) + new Input('b', DType::BFloat16), fn() => new Input('a', DType::UInt64) + new Input('b', DType::Int8),
    fn() => new Input('a', DType::Float32) << 1, fn() => new Input('a', DType::Bool) + 1, fn() => ~new Input('a', DType::Float32),
    fn() => new Input('a', DType::Complex64) % 1, fn() => -new Input('a', DType::UInt16)] as $f) echo E($f), "\n";
// an Expression of undeclared dtype: built now, checked when computed
$u = new Input('u');
echo get_debug_type($u % 2), ' ', C($u % 2, ['u' => T(DType::Int32, [2], [-5, 5])]), "\n";
--EXPECT--
896 cases, 0 differ from ext-buffers
Skein\Add Skein\Add Skein\Add Skein\Sub Skein\Fmod Skein\Sub Skein\BitwiseLeftShift Skein\BitwiseXor Skein\Neg Skein\Neg Skein\Mul Buffers\Tensor
Int32[-1,1,-2] Int32[2,1,1]
0 2
ValueError: Shapes [3] and [4] cannot be broadcast together unchanged
ValueError: Operand -1 does not fit the dtype UInt8 of the other operand unchanged
TypeError: Unsupported operand types: Sensor % Skein\Input
TypeError: Unsupported operand types: Skein\Input + string
TypeError: Unsupported operand types: Skein\Input + null
TypeError: Unsupported operand types: Skein\Input + stdClass
TypeError: a PHP array is not a tensor; use Tensor::fromArray()
TypeError: a PHP array is not a tensor; use Tensor::fromArray()
"Skein\\Expression(input) (an input without a value: Skein\\eager() binds them)a"
Skein\Add
TypeError: Unsupported operand dtypes for +: Float16 and BFloat16 have no common dtype; convert() one of them
TypeError: Unsupported operand dtypes for +: UInt64 and Int8 have no common dtype; convert() one of them
TypeError: Unsupported operand dtypes for <<: Float32 and int (bitwise operators and shifts need integer operands)
TypeError: Unsupported operand dtypes for +: Bool and int (Bool combines only with Bool; convert() to an integer dtype)
TypeError: Unsupported operand dtype for ~: Float32 (integer and Bool tensors only)
TypeError: Unsupported operand dtype for %: complex tensors take + - * / and ** (% and the bitwise operators need real or integer operands)
ValueError: Operand -1 does not fit the dtype UInt16 of the other operand
Skein\Fmod Int32[-1,1]
