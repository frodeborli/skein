<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * Writes the parsers generated from skein.cpeg: skein.c and skein.h (C99), skein.cjs (JavaScript) and skein.py (Python). They are build
 * products, not kept in the repository: regenerate them with the same charm/parsing release whenever skein.cpeg changes.
 *
 *   CHARM_PARSING=<a checkout of charm/parsing 0.3.0, composer installed> php skeinlang/generate.php <out dir>
 */
use Charm\Parsing\Compiler\Portable\{CGenerator, JsGenerator, Program, PythonGenerator};
$charm = getenv('CHARM_PARSING');
$out = $argv[1] ?? null;
if (!$charm || !is_file("$charm/vendor/autoload.php") || !$out) {
    fwrite(STDERR, "usage: CHARM_PARSING=<charm/parsing checkout> php generate.php <out dir>\n");
    exit(2);
}
require "$charm/vendor/autoload.php";
$p = Program::fromGrammar((new Charm\Parsing\GrammarParser())->parse(file_get_contents(__DIR__ . '/skein.cpeg'), 'skein.cpeg'));
@mkdir($out, 0777, true);
$c = (new CGenerator())->generate($p, 'skein', 'skein.h');
file_put_contents("$out/skein.c", $c['c']);
file_put_contents("$out/skein.h", $c['h']);
file_put_contents("$out/skein.cjs", (new JsGenerator())->generate($p, 'skein'));
file_put_contents("$out/skein.py", (new PythonGenerator())->generate($p, 'skein'));
echo "wrote skein.c, skein.h, skein.cjs and skein.py to $out\n";
