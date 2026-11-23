<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * (round 94) Writes the PHP facades of the model recipes: models/<domain>/<name>.skein -> bindings/php/skein-std/src/<Domain>/<Name>.php, the
 * class Skein\<Domain>\<Name> (Skein\Llm\Qwen3_5). Each function of the recipe's config, f(cfg, a, b) or f(cfg, a) => (x: f32[n, d], w) => ...,
 * becomes a typed method that calls it (Skein\Recipe::call()): the parameters after cfg are values known when building, the lambda's are
 * tensors (w, the weights, the base class gives). Documentation from the recipe's comments. The signatures come from libskein
 * (Skein\lang\signatures()), never from parsing the text here.
 *
 *   php tools/gen-facades.php          write them
 *   php tools/gen-facades.php --check  exit 1 if a committed facade is not what the recipes give (a gate)
 *
 * Included with $argv set (skein-std's LangTest), it returns the number of stale facades instead of exiting.
 */
$root = dirname(__DIR__);
$check = in_array('--check', $argv, true);
$stale = 0;
foreach (glob("$root/models/*/*.skein") as $file) {
    $domain = basename(dirname($file));
    $name = basename($file, '.skein');
    $class = ucfirst($name);
    $ns = 'Skein\\' . ucfirst($domain);
    $sig = Skein\lang\signatures($file);
    $fns = array_column($sig['functions'], null, 'name');
    $base = $domain === 'llm' && isset($fns['decoder'], $fns['states']) ? '\\Skein\\Llm\\CausalRecipe' : '\\Skein\\Recipe';
    $doc = fn(string $text, string $pad) => implode("\n", array_map(fn($l) => rtrim("$pad * $l"), explode("\n", $text)));
    $php = fn(string $type) => match (true) { $type === 'int' => 'int', $type === 'float' => 'float', $type === 'bool' => 'bool', $type === '' => 'mixed', default => '\\Buffers\\Tensor|\\Skein\\Expression' };
    $methods = [];
    foreach ($sig['functions'] as $f) {
        if (($f['params'][0]['name'] ?? '') !== 'cfg') continue;   // (a helper, not a function of the config)
        $lits = array_slice($f['params'], 1);
        $tens = array_values(array_filter($f['returns']['params'] ?? [], fn($p) => $p['name'] !== 'w'));
        $all = [...$lits, ...$tens];
        $params = $tags = [];
        foreach ($lits as $p) { $params[] = $php($p['type']) . ' $' . $p['name']; $tags[] = '@param ' . $php($p['type']) . ' $' . $p['name'] . ($p['type'] !== '' ? " ({$p['type']}, known when building)" : ' (known when building: an int, float, bool, string or DType)'); }
        foreach ($tens as $p) {   // (an untyped parameter of the model: a tensor or a record of them, given as an array)
            $t = $p['type'] === '' ? '\\Buffers\\Tensor|\\Skein\\Expression|array' : $php($p['type']);
            $params[] = "$t \${$p['name']}";
            $tags[] = "@param $t \${$p['name']}" . ($p['type'] !== '' ? " {$p['type']}" : ' (a record: name => Tensor|Expression)');
        }
        $tags[] = '@return array<string, \\Skein\\Expression> the result\'s tensors by name';
        $litArr = '[' . implode(', ', array_map(fn($p) => '$' . $p['name'], $lits)) . ']';
        $tenArr = isset($f['returns']) ? '[' . implode(', ', array_map(fn($p) => "'{$p['name']}' => \${$p['name']}", $tens)) . ']' : 'null';
        $methods[] = "    /**\n" . $doc($f['doc'] !== '' ? $f['doc'] : "{$f['name']}() of the recipe", '    ') . "\n     *\n" . implode("\n", array_map(fn($t) => "     * $t", $tags)) . "\n     */\n"
            . "    public function {$f['name']}(" . implode(', ', $params) . "): array\n    {\n        return \$this->call('{$f['name']}', $litArr, $tenArr)['outputs'];\n    }";
    }
    $rel = "models/$domain/$name.skein";
    $out = "<?php // SPDX-License-Identifier: MIT OR Apache-2.0\n// Generated from $rel by tools/gen-facades.php: do not edit (regenerate).\nnamespace $ns;\n\n/**\n" . $doc($sig['doc'], '') . "\n *\n * The recipe: $rel.\n */\nfinal class $class extends $base\n{\n    public const RECIPE = '$domain/$name.skein';\n\n" . implode("\n\n", $methods) . "\n}\n";
    $dest = "$root/bindings/php/skein-std/src/" . ucfirst($domain) . "/$class.php";
    if ($check) {
        if (!is_file($dest) || file_get_contents($dest) !== $out) { echo "stale: $dest (php tools/gen-facades.php)\n"; $stale++; }
        continue;
    }
    if (!is_dir(dirname($dest))) mkdir(dirname($dest), 0777, true);
    file_put_contents($dest, $out);
    echo "wrote $dest\n";
}
if (count(get_included_files()) > 1 && realpath(get_included_files()[0]) !== realpath(__FILE__)) return $stale;
exit($stale ? 1 : 0);
