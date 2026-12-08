--TEST--
(ternary round 6) the fold cache: a folded part that reads a weight file (and otherwise files or small tables) is written to <cache dir>/fold and mapped from there: another process maps it (the same bits); a part of tables only (an arange's arithmetic) is computed again, not cached; a weight file that changed is folded again; SKEIN_FOLD_CACHE=0 computes every part, the same bits. (ternary round 7) A process's first use of the cache removes the files of weight files that changed or are gone, files of another format and temporary files left more than an hour ago
--SKIPIF--
<?php if (!extension_loaded('skein') || getenv('SKEIN_NO_FOLD')) die('skip'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Arange, Cast, Graph, Input, MatMul, Take};

if (($argv[1] ?? '') === 'run') {   // a process: the graph over the weight file, its parts' counts and the result's bits
    $w = Buffer::fromFile($argv[2])->view(DType::Float32, [256, 64]);
    $idx = Tensor::fromArray([3, 1, 0, 2, 255, 128, 7, 6, 5, 4, 200, 100, 50, 25, 12, 9], DType::Int64);
    $idx = $idx->buffer->readOnly()->view(DType::Int64, [16]);
    $pos = new Cast(new Arange(64) * 2 + 1, DType::Float32);
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [2, 16]), new Take($w, $idx, 0)) * 0.5 + $pos]);
    $p = new Skein\Project(backend: 'reference');
    $y = $p->compute($g, ['x' => Tensor::fromArray([range(1, 16), range(-8, 7)], DType::Float32)])[0];
    $s = $p->stats($g);
    echo 'computed ', $s['fold_evaluations'], ', mapped ', $s['fold_loads'], ', swept ', $s['fold_swept'], ', ', md5($y->buffer->toString());
    exit;
}
$dir = sys_get_temp_dir() . '/skein-fold-cache-' . getmypid();
@mkdir($dir);
$file = "$dir/w.bin";
file_put_contents($file, pack('f*', ...array_map(fn($k) => ($k % 251) - 125.25, range(0, 256 * 64 - 1))));
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (macOS: no /proc; as deterministic_plan.phpt)
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$child = fn(string $env, ?string $w = null) => trim((string)shell_exec("$env SKEIN_CACHE_DIR=" . escapeshellarg("$dir/cache") . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' run ' . escapeshellarg($w ?? $file) . ' 2>&1'));
$bits = fn(string $r) => substr($r, -32);

$first = $child('');
echo 'first process: ', substr($first, 0, -34), "\n";
echo 'cache files: ', count(glob("$dir/cache/fold/*.bin")), "\n";
$second = $child('');
echo 'second process: ', substr($second, 0, -34), ', the same bits: ', var_export($bits($first) === $bits($second), true), "\n";
$off = $child('SKEIN_FOLD_CACHE=0');
echo 'SKEIN_FOLD_CACHE=0: ', substr($off, 0, -34), ', the same bits: ', var_export($bits($first) === $bits($off), true), "\n";

file_put_contents($file, pack('f*', ...array_map(fn($k) => ($k % 241) - 120.5, range(0, 256 * 64 - 1))));   // the weight file changed
touch($file, time() + 5);
$changed = $child('');
$fresh = $child('SKEIN_FOLD_CACHE=0');
echo 'weight file changed: ', substr($changed, 0, -34), ', bits of the new weights: ', var_export($bits($changed) === $bits($fresh) && $bits($changed) !== $bits($first), true), "\n";
echo 'cache files: ', count(glob("$dir/cache/fold/*.bin")), "\n";   // (the file of the weights before the change removed)

// the weight file gone, a file of an older format, a temporary file a writer left two hours ago and one being written now: another model's process
file_put_contents("$dir/cache/fold/00000000000000000000000000000000.bin", "SKFOLD1\0" . str_repeat("\0", 4096));
file_put_contents("$dir/cache/fold/old.bin.1.0x1.tmp", 'x'); touch("$dir/cache/fold/old.bin.1.0x1.tmp", time() - 7200);
file_put_contents("$dir/cache/fold/new.bin.2.0x2.tmp", 'x');
unlink($file);
file_put_contents("$dir/w2.bin", pack('f*', ...array_map(fn($k) => ($k % 233) - 116.5, range(0, 256 * 64 - 1))));
$other = $child('', "$dir/w2.bin");
echo 'another weight file: ', substr($other, 0, -34), "\n";
echo 'cache files: ', count(glob("$dir/cache/fold/*.bin")), ', temporary files: ', implode(' ', array_map('basename', glob("$dir/cache/fold/*.tmp"))), "\n";
exec('rm -rf ' . escapeshellarg($dir));
?>
--EXPECT--
first process: computed 2, mapped 0, swept 0
cache files: 1
second process: computed 1, mapped 1, swept 0, the same bits: true
SKEIN_FOLD_CACHE=0: computed 2, mapped 0, swept 0, the same bits: true
weight file changed: computed 2, mapped 0, swept 1, bits of the new weights: true
cache files: 1
another weight file: computed 2, mapped 0, swept 3
cache files: 1, temporary files: new.bin.2.0x2.tmp
