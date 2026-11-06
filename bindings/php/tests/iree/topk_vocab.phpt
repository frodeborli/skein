--TEST--
iree: topk over a full vocabulary (248,320 logits, the Qwen3.5 head) on every IREE target equals the reference backend: k = 1 and 8, largest and smallest, ties (the lower index wins), NaN (the greatest), -inf, Float32 and Float16, two rows; and along the first axis
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Input, Graph};
use function Skein\{topk, cast};

$targets = ['iree-cpu' => 'cpu'];
foreach (Skein\iree\devices() as $d) if ($d['kind'] !== 'cpu' && !str_contains($d['label'], 'llvmpipe') && !getenv('SKEIN_IREE_NO_GPU')) $targets[$d['kind']] ??= $d['name'];
$n = 248320;
mt_srand(11);
$v = [];
for ($r = 0; $r < 2; $r++) for ($i = 0; $i < $n; $i++) $v[] = mt_rand(0, 4000) / 64;   // many ties
// row 0: the maximum twice (the lower index wins), a -inf; row 1: a NaN (the greatest) and the maximum tied with it elsewhere
$v[100] = 90.0; $v[200000] = 90.0; $v[5] = -INF; $v[7] = -1000.0;
$v[$n + 150000] = NAN; $v[$n + 3] = 90.0; $v[$n + 247000] = 90.0;
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [2, $n]);
$xt = Buffer::fromString(pack('g*', ...array_merge(...array_map(null, array_slice($v, 0, $n), array_slice($v, $n)))))->view(DType::Float32, [$n, 2]);
$key = fn($t) => json_encode(vals($t));
$all = [];
foreach ($targets as $name => $dev) {
    $bad = [];
    foreach ([DType::Float32, DType::Float16] as $dt) {
        foreach ([[1, -1, true], [8, -1, true], [8, -1, false], [3, 0, true]] as [$k, $axis, $largest]) {
            $in = new Input('x', DType::Float32, $axis === 0 ? [$n, 2] : [2, $n]);
            [$tv, $ti] = topk(cast($in, $dt), $k, $axis, $largest);
            $g = new Graph(['v' => cast($tv, DType::Float32), 'i' => $ti]);
            $xin = ['x' => $axis === 0 ? $xt : $x];
            $want = $g->withBackend('reference')->compute($xin);
            try {
                $got = $g->withBackend('iree', $dev === 'cpu' ? [] : ['target' => $dev])->compute($xin);
                if ($key($got[0]) !== $key($want[0]) || $key($got[1]) !== $key($want[1])) $bad[] = "{$dt->name} k=$k axis=$axis largest=" . (int)$largest . ': ' . $key($got[1]) . ' instead of ' . $key($want[1]);
            } catch (Throwable $e) { $bad[] = "{$dt->name} k=$k axis=$axis: " . substr($e->getMessage(), 0, 300); }
        }
    }
    if ($bad) echo "$name: ", implode("\n  ", ['DIFFERS', ...$bad]), "\n";
    else $all[] = $name;
}
echo count($all) === count($targets) ? 'equal on every target: ' . implode(', ', $all) : 'not every target', "\n";
?>
--EXPECTF--
equal on every target: iree-cpu%A
