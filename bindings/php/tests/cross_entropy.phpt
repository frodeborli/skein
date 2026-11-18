--TEST--
cross_entropy(): torch.nn.functional.cross_entropy's values: any leading shape, reduction mean/sum/none, ignore_index; errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{CrossEntropy, Reduction};
$ints = fn(array $s, array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $s);
mt_srand(3);
$l = []; for ($i = 0; $i < 2 * 3 * 5; $i++) $l[] = mt_rand(-3000, 3000) / 1000;
$logits = Buffer::fromString(pack('g*', ...$l))->view(DType::Float32, [2, 3, 5]);
$t = [4, -100, 0, 2, 2, -100];
$rows = [];   /* the definition: logsumexp(row) - row[target], in double precision */
foreach ($t as $r => $c) {
    $row = array_slice($l, 5 * $r, 5);
    $m = max($row); $s = 0.0; foreach ($row as $v) $s += exp($v - $m);
    $rows[] = $c < 0 ? 0.0 : $m + log($s) - $row[$c];
}
$kept = array_filter($t, fn($c) => $c >= 0);
$got = fn($e) => is_array($v = $e->compute()->toArray()) ? $v : [$v];
$close = fn(array $a, array $b) => max(array_map(fn($x, $y) => abs($x - $y), $a, $b)) < 1e-5 ? 'ok' : 'off: ' . json_encode([$a, $b]);
echo 'mean, ignore_index: ', $close($got(new CrossEntropy($logits, $ints([2, 3], $t), Reduction::Mean, -100)), [array_sum($rows) / count($kept)]), "\n";
echo 'sum, ignore_index: ', $close($got(new CrossEntropy($logits, $ints([2, 3], $t), Reduction::Sum, -100)), [array_sum($rows)]), "\n";
$none = new CrossEntropy($logits, $ints([2, 3], $t), Reduction::None, -100);
echo 'none: shape ', json_encode($none->shape->toArray()), ' ', $close(array_merge(...$none->compute()->toArray()), $rows), "\n";
echo 'one row: ', $close($got(new CrossEntropy($logits[0][0], $ints([], [4]))), [$rows[0]]), "\n";
echo 'everything ignored: ', is_nan($got(new CrossEntropy($logits[0], $ints([3], [-100, -100, -100]), Reduction::Mean, -100))[0]) ? 'NaN (PyTorch\'s)' : 'not NaN', "\n";
foreach ([fn() => new CrossEntropy($logits, $ints([2, 3], $t), 'avg'), fn() => new CrossEntropy($logits, $ints([3, 2], $t))] as $f)
    try { $f(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECTF--
mean, ignore_index: ok
sum, ignore_index: ok
none: shape [2,3] ok
one row: ok
everything ignored: NaN (PyTorch's)
TypeError: Skein\CrossEntropy::__construct(): Argument #3 ($reduction) must be of type Skein\Reduction, string given
%s: cross_entropy(): the targets have the shape of the logits without their last axis (the classes)
