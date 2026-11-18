<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// Prints a parse tree compactly: CHARM_PARSING=<charm/parsing checkout> php sexpr.php 'source' (or a file path)
require getenv('CHARM_PARSING') . '/vendor/autoload.php';
function sx($n) {
    if ($n === null) return '_';
    if (is_string($n) || is_int($n)) return (string)$n;
    if (is_bool($n)) return $n ? 'true' : 'false';
    if (!isset($n['kind'])) return '[' . implode(' ', array_map('sx', $n)) . ']';
    $k = $n['kind']; unset($n['kind'], $n['line'], $n['col']);
    if (in_array($k, ['name', 'number', 'string'])) return reset($n);
    return "($k " . implode(' ', array_map('sx', $n)) . ")";
}
$src = is_file($argv[1]) ? file_get_contents($argv[1]) : $argv[1];
try { echo sx(Charm\cpeg_parse(file_get_contents(__DIR__ . '/skein.cpeg'), $src)), "\n"; }
catch (Throwable $e) { echo 'ERROR: ', $e->getMessage(), "\n"; }
