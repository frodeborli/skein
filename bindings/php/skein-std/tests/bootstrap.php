<?php
/** A tiny test harness: t('name', fn() => ...) runs a case, check()/close() assert. Run: php -d extension=... tests/run.php [filter] */
use Buffers\{Buffer, DType, Tensor};

require __DIR__ . '/../vendor/autoload.php';

$GLOBALS['__t'] = ['pass' => 0, 'fail' => 0];

function t(string $name, callable $fn): void
{
    $filter = $GLOBALS['argv'][1] ?? '';
    if ($filter !== '' && !str_contains($name, $filter)) {
        return;
    }
    try {
        $fn();
        $GLOBALS['__t']['pass']++;
        echo "ok   $name\n";
    } catch (Throwable $e) {
        $GLOBALS['__t']['fail']++;
        echo "FAIL $name: ", get_class($e), ': ', $e->getMessage(), "\n    at ", $e->getFile(), ':', $e->getLine(), "\n";
    }
}

function check(bool $ok, string $msg = 'assertion failed'): void
{
    if (!$ok) {
        throw new RuntimeException($msg);
    }
}

/** a Float32 tensor from a flat list */
function F(array $flat, ?array $shape = null, DType $dt = DType::Float32): Tensor
{
    $shape ??= [count($flat)];
    $fmt = match ($dt) { DType::Float32 => 'g', DType::Float64 => 'e', default => throw new InvalidArgumentException('F(): Float32 or Float64') };
    return Buffer::fromString(pack($fmt . '*', ...$flat))->view($dt, $shape);
}

function I(array $flat, ?array $shape = null, DType $dt = DType::Int64): Tensor
{
    $shape ??= [count($flat)];
    return Buffer::fromString(pack($dt === DType::Int64 ? 'q*' : 'l*', ...$flat))->view($dt, $shape);
}

/** the flat list of a tensor or expression (computed with the default backend) */
function flat(Tensor|Skein\Expression $x): array
{
    $t = $x instanceof Tensor ? $x : $x->compute();
    $t = Skein\contiguous($t)->compute();
    $out = [];
    $walk = function ($v) use (&$out, &$walk) {
        if (is_array($v)) { foreach ($v as $e) { $walk($e); } } else { $out[] = $v; }
    };
    $walk($t->jsonSerialize());
    return $out;
}

function close(array $got, array $want, float $tol = 1e-5, string $what = ''): void
{
    check(count($got) === count($want), "$what: " . count($got) . ' elements, expected ' . count($want));
    foreach ($want as $i => $w) {
        $g = $got[$i];
        $d = \abs((float)$g - (float)$w);
        if ($d > $tol * \max(1.0, \abs((float)$w))) {
            throw new RuntimeException("$what: element $i is $g, expected $w (difference $d)");
        }
    }
}

function finish(): never
{
    $r = $GLOBALS['__t'];
    echo "\n{$r['pass']} passed, {$r['fail']} failed\n";
    exit($r['fail'] ? 1 : 0);
}
