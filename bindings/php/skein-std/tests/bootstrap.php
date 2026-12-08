<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/** A tiny test harness: t('name', fn() => ...) runs a case, check()/close() assert. Run: php -d extension=... tests/run.php [filter] */
use Buffers\{Buffer, DType, Tensor};
use Skein\Contiguous;

/* the autoloader must load every file composer.json lists (vendor/ is not in git: a checkout or a copy keeps an old one, and tests of the
 * functions it misses fail as undefined): regenerated here when it does not */
(function () {
    $root = dirname(__DIR__);
    $want = json_decode(file_get_contents("$root/composer.json"), true)['autoload']['files'] ?? [];
    $have = @file_get_contents("$root/vendor/composer/autoload_files.php") ?: '';
    $missing = array_filter($want, fn($f) => !str_contains($have, "'/$f'"));
    if ($missing === [] && is_file("$root/vendor/autoload.php")) return;
    fwrite(STDERR, 'tests: the autoloader lacks ' . (implode(', ', $missing) ?: 'vendor/autoload.php') . ": composer dump-autoload\n");
    passthru('composer dump-autoload -q --working-dir=' . escapeshellarg($root), $rc);
    if ($rc !== 0) { fwrite(STDERR, "tests: composer dump-autoload failed; run it in $root\n"); exit(1); }
})();
require __DIR__ . '/../vendor/autoload.php';

/* the tests compare exact meanings (the reference, PyTorch in Float32/Float64, finite differences): prefer 'accuracy' (Float32 products at
 * 'highest', no fused kernels, deterministic), not the default project's 'speed'; a test that measures another setting makes its own Project */
function P(): Skein\Project
{
    static $p;
    return $p ??= new Skein\Project(prefer: 'accuracy');
}

/* (widen round 14) the tests load models, as README-PHP.md's Setup says to run them: without PHP's memory limit. Set here, for every test: it was
 * set by some tests' ini_set(), which stays for the rest of the process, so a test after one of them passed in the full run and ran out of
 * PHP's 128M when a filter ran it alone */
ini_set('memory_limit', '-1');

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
    // (round 100) a test's models, plans and devices' memory are freed before the next: a reference cycle among its objects kept a
    // 12B model's 7.5 GB on the card until PHP's collector ran, and a later test ran out of device memory
    gc_collect_cycles();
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

/** the flat list of a tensor or expression (computed in P()) */
function flat(Tensor|Skein\Expression $x): array
{
    $t = $x instanceof Tensor ? $x : P()->compute($x);
    $t = P()->compute(new Contiguous($t));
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
