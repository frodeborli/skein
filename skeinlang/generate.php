<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The parsers generated from skein.cpeg.
 *
 *   CHARM_PARSING=<a checkout of charm/parsing 0.3.0, composer installed> php skeinlang/generate.php <out dir>
 *       writes skein.c and skein.h (C99), skein.cjs (JavaScript) and skein.py (Python): build products, not kept in the repository
 *   CHARM_PARSING=... php skeinlang/generate.php --core
 *       writes libskein's copy, core/src/lang/skl.c and skl.h (the C parser with the prefix skl_, our SPDX line on top), which is
 *       committed so that building libskein needs neither PHP nor charm/parsing
 *   CHARM_PARSING=... php skeinlang/generate.php --check-core
 *       exit 1 if the committed copy is not what --core writes (the gate: regenerate after every change to skein.cpeg)
 */
use Charm\Parsing\Compiler\Portable\{CGenerator, JsGenerator, Program, PythonGenerator};
$charm = getenv('CHARM_PARSING');
$out = $argv[1] ?? null;
if (!$charm || !is_file("$charm/vendor/autoload.php") || !$out) {
    fwrite(STDERR, "usage: CHARM_PARSING=<charm/parsing checkout> php generate.php <out dir> | --core | --check-core\n");
    exit(2);
}
require "$charm/vendor/autoload.php";
$p = Program::fromGrammar((new Charm\Parsing\GrammarParser())->parse(file_get_contents(__DIR__ . '/skein.cpeg'), 'skein.cpeg'));

if ($out === '--core' || $out === '--check-core') {
    $dir = dirname(__DIR__) . '/core/src/lang';
    $c = (new CGenerator())->generate($p, 'skl', 'skl.h');
    $spdx = "// SPDX-License-Identifier: MIT OR Apache-2.0\n";
    $files = ["$dir/skl.c" => $spdx . $c['c'], "$dir/skl.h" => $spdx . $c['h']];
    if ($out === '--check-core') {
        $stale = [];
        foreach ($files as $f => $want) if (!is_file($f) || file_get_contents($f) !== $want) $stale[] = basename($f);
        if ($stale) { fwrite(STDERR, 'stale: core/src/lang/' . implode(', core/src/lang/', $stale) . " (php skeinlang/generate.php --core)\n"); exit(1); }
        echo "core/src/lang/skl.c and skl.h are what skein.cpeg generates\n";
        exit(0);
    }
    @mkdir($dir, 0777, true);
    foreach ($files as $f => $c) file_put_contents($f, $c);
    echo "wrote core/src/lang/skl.c and skl.h\n";
    exit(0);
}

@mkdir($out, 0777, true);
$c = (new CGenerator())->generate($p, 'skein', 'skein.h');
file_put_contents("$out/skein.c", $c['c']);
file_put_contents("$out/skein.h", $c['h']);
file_put_contents("$out/skein.cjs", (new JsGenerator())->generate($p, 'skein'));
file_put_contents("$out/skein.py", (new PythonGenerator())->generate($p, 'skein'));
echo "wrote skein.c, skein.h, skein.cjs and skein.py to $out\n";
