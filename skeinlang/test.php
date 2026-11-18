<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * SkeinLang's gate: every example parses, and the four parsers of skein.cpeg (PHP's compiled parser and the C, JavaScript and Python ones
 * generated from it) give identical trees, and identical errors for three broken inputs. Exit 1 on any difference.
 *
 *   CHARM_PARSING=<a checkout of charm/parsing 0.3.0, composer installed> php skeinlang/test.php
 *
 * Needs gcc, node and python3 (charm/parsing's charm-tests/support/targets.php builds and caches the generated parsers in the temp dir).
 */
$charm = getenv('CHARM_PARSING');
if (!$charm || !is_file("$charm/vendor/autoload.php") || !is_file("$charm/charm-tests/support/targets.php")) {
    fwrite(STDERR, "CHARM_PARSING must name a checkout of charm/parsing with its vendor/ installed\n");
    exit(2);
}
require "$charm/vendor/autoload.php";
require "$charm/charm-tests/support/targets.php";

$text = file_get_contents(__DIR__ . '/skein.cpeg');
$bad = 0;

$inputs = [];
foreach (glob(__DIR__ . '/examples/*.skein') as $f) $inputs[basename($f)] = file_get_contents($f);
foreach ($inputs as $name => $src) {
    try {
        $r = Charm\cpeg_parse($text, $src);
        echo $name, ": ", $r === null ? 'NULL' : 'parses', "\n";
        if ($r === null) $bad++;
    } catch (Throwable $e) { $bad++; echo $name, ": ", get_class($e), ": ", $e->getMessage(), "\n"; }
}

$targets = targets_enabled();
if ($targets !== ['c', 'js', 'python']) {
    echo "targets: only ", implode(', ', $targets) ?: 'none', " (gcc, node and python3 are needed)\n";
    exit(1);
}
$g = (new Charm\Parsing\GrammarParser())->parse($text, 'skein.cpeg');
$inputs['err-1'] = "a +\n  b *"; $inputs['err-2'] = "f(x) => ;"; $inputs['err-3'] = "{ let a = 1 }";
putenv('CHARM_COMPILED=1');
foreach ($inputs as $name => $src) {
    try { $php = ['ok', Charm\cpeg_parse($text, $src)]; }
    catch (Throwable $e) {
        $php = property_exists($e, 'committed')
            ? ['err', $e->committed, $e->sourceLine, $e->sourceColumn, $e->offset, $e->found, $e->expected]
            : ['phperr', get_class($e) . ': ' . $e->getMessage()];
    }
    $line = str_pad($name, 20) . ' php:' . $php[0];
    foreach ($targets as $t) {
        $d = $php[0] === 'phperr' ? 'php: ' . $php[1] : targets_compare($t, $php, targets_run($t, $text, $g, $src));
        if ($d !== null) $bad++;
        $line .= " $t:" . ($d === null ? 'same' : "DIFF[$d]");
    }
    echo $line, "\n";
}
echo $bad ? "$bad problems\n" : "every example parses; php, c, js and python give identical trees\n";
exit($bad ? 1 : 0);
