--TEST--
ggml: the plans of a device share one graph memory (a plan run again after another laid it out differently gives its results: regression, it read stale addresses); take() of an input's rows at host-read indices (views at the slots) and where() with a condition per row equal the reference backend; a large input from the host (no memory until a run uploads it) read through views, uploaded twice
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip backend not available'); ?>
--INI--
memory_limit=-1
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, mul, matmul, tanh, take, where, equal};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }
function I(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape); }
function flat($t): array { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->jsonSerialize(); array_walk_recursive($a, function ($v) use (&$o) { $o[] = $v; }); return $o; }
function far(array $a, array $b, float $tol): bool { foreach ($a as $i => $v) if (abs($v - $b[$i]) > $tol) return true; return count($a) !== count($b); }

$x = new Input('x', DType::Float32, [4, 64]);
$m = F(array_map(fn($i) => sin($i * 0.3) / 8, range(0, 64 * 64 - 1)), [64, 64]);
$small = new Graph(['y' => tanh(matmul($x, $m))]);
$X = new Input('X', DType::Float32, [512, 512]);   // (elementwise: ggml-metal declines Float32 products of more than 8 rows at 'medium')
$h = $X;
for ($i = 0; $i < 4; $i++) $h = tanh(add(mul($h, $h), 0.5));
$big = new Graph(['y' => $h]);
$xv = F(array_map(fn($i) => cos($i * 0.11), range(0, 4 * 64 - 1)), [4, 64]);
$Xv = F(array_map(fn($i) => sin($i * 0.013), range(0, 512 * 512 - 1)), [512, 512]);
$want = flat($small->withBackend('reference')->compute(['x' => $xv])[0]);

// a pool [S=5, 3, 4, 8] of states, rows at slots read on the host; zeroed where the row's position is 0 (a per-row condition)
$pool = new Input('pool', DType::Float32, [5, 3, 4, 8]);
$slots = new Input('slots', DType::Int64, [2]);
$pos = new Input('pos', DType::Int64, [2, 1, 1, 1]);
$rows = take($pool, $slots, 0);
$pg = new Graph(['one' => take($pool, new Input('slot', DType::Int64, [1]), 0), 'rows' => $rows, 'reset' => where(equal($pos, 0), 0.0, $rows)]);
$pv = F(array_map(fn($i) => $i * 0.5 - 100, range(0, 5 * 3 * 4 * 8 - 1)), [5, 3, 4, 8]);
$pin = fn(array $s, array $p, int $one) => ['pool' => $pv, 'slots' => I($s, [2]), 'pos' => I($p, [2, 1, 1, 1]), 'slot' => I([$one], [1])];

// a large input (20 MB: no memory of its own until uploaded), its rows read through views
$L = new Input('L', DType::Float32, [5, 1024, 1024]);
$lg = new Graph(['r' => take($L, new Input('ls', DType::Int64, [2]), 0)]);
$lin = fn(float $c, array $sl) => ['L' => F(array_map(fn($i) => $i * $c, range(0, 5 * 1024 * 1024 - 1)), [5, 1024, 1024]), 'ls' => I($sl, [2])];

foreach (Skein\backends()['ggml'] as $dv) {
    $s = $small->withBackend('ggml', ['device' => $dv]);
    $b = $big->withBackend('ggml', ['device' => $dv]);
    $r1 = flat($s->compute(['x' => $xv])[0]);
    $b->compute(['X' => $Xv]);   // (a larger graph: the memory grows and is laid out for it)
    $r2 = flat($s->compute(['x' => $xv])[0]);
    echo "$dv: small, big, small: ", far($r1, $want, 1e-3) || far($r2, $want, 1e-3) ? 'WRONG' : 'equal', "\n";
    $pgd = $pg->withBackend('ggml', ['device' => $dv]);
    $ok = true;
    foreach ([[[3, 1], [0, 7], 4], [[0, 4], [5, 0], 2], [[2, 2], [0, 0], 0]] as [$sl, $ps, $one]) {
        $got = array_map('flat', $pgd->compute($pin($sl, $ps, $one)));
        $ref = array_map('flat', $pg->withBackend('reference')->compute($pin($sl, $ps, $one)));
        foreach ($got as $k => $g) if ($g !== $ref[$k]) $ok = false;
    }
    echo "$dv: pool rows at slots, reset per row: ", $ok ? 'equal' : 'DIFFERENT', "\n";
    $lgd = $lg->withBackend('ggml', ['device' => $dv]);
    $ok = true;
    foreach ([[0.5, [4, 0]], [-0.25, [1, 3]]] as [$c, $sl]) {
        $got = flat($lgd->compute($lin($c, $sl))[0]);
        foreach ($sl as $k => $row) if ($got[$k * 1048576 + 777] !== (float)(($row * 1048576 + 777) * $c)) $ok = false;
    }
    echo "$dv: a large input uploaded twice: ", $ok ? 'equal' : 'DIFFERENT', "\n";
    try { $pgd->compute($pin([5, 1], [1, 1], 0)); echo "$dv: slot 5 of 5: no error\n"; } catch (Throwable $e) { echo "$dv: slot 5 of 5: ", str_contains($e->getMessage(), 'not a slot') ? 'refused' : $e->getMessage(), "\n"; }
}
?>
--EXPECTREGEX--
(ggml-\S+: small, big, small: equal\nggml-\S+: pool rows at slots, reset per row: equal\nggml-\S+: a large input uploaded twice: equal\nggml-\S+: slot 5 of 5: refused\n?)+
