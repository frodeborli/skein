--TEST--
operators on Expressions promote dtypes exactly as ext-buffers does: every row of ext-buffers' tests/promotion.tsv (the shared conformance table), an Expression in place of each tensor operand, PHP scalars as given; "error": the operator throws
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\Input;

error_reporting(E_ALL & ~E_DEPRECATED);   /* (a PHP float left of % & | ^ << >>: PHP converts it to int first, with its own deprecation; the table's answer is an error) */

$dt = [];
foreach (DType::cases() as $c) $dt[strtolower($c->name)] = $c;
$operand = function (string $n, string $hole) use ($dt) {
    return match ($n) {
        'php-int' => 3, 'php-float' => 1.5, 'php-bool' => true,
        default => new Input($hole, $dt[str_replace('_', '', $n)] ?? throw new Error("no DType $n"), [2]),
    };
};
$apply = fn(string $op, $a, $b) => match ($op) {
    '+' => $a + $b, '-' => $a - $b, '*' => $a * $b, '/' => $a / $b, '%' => $a % $b, '**' => $a ** $b,
    '<<' => $a << $b, '>>' => $a >> $b, '&' => $a & $b, '|' => $a | $b, '^' => $a ^ $b, '~' => ~$a,
};
$rows = file(__DIR__ . '/promotion.tsv', FILE_IGNORE_NEW_LINES);   /* (ext-buffers 77240c5's tests/promotion.tsv: copy it again when the pin moves) */
array_shift($rows);
$checked = $wrong = $skipped = 0;
foreach ($rows as $row) {
    [$a, $b, $op, $want] = explode("\t", $row);
    if (str_starts_with($a, 'php-') && ($b === '-' || str_starts_with($b, 'php-'))) { $skipped++; continue; }   /* (no tensor: PHP's own arithmetic) */
    try {
        $x = $operand($a, 'a');
        $y = $b === '-' ? null : $operand($b, 'b');
        $r = $apply($op, $x, $y);
        $got = array_search($r->dtype, $dt, true);
    } catch (Throwable $e) {
        $got = 'error';
    }
    $checked++;
    if ($got !== str_replace('_', '', $want) && $wrong++ < 30) echo "$a $op $b: got $got, table says $want", $got === 'error' ? ' (' . get_class($e) . ': ' . $e->getMessage() . ')' : '', "\n";
}
echo "checked $checked, wrong $wrong, both PHP scalars $skipped\n";
?>
--EXPECT--
checked 13408, wrong 0, both PHP scalars 102
