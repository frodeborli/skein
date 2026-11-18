<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The listing of docs/design/api-inventory.md: every public class, interface, enum, function, method, constant and property of the skein
 * extension and skein-std, by namespace, with its signature (reflection), the first sentence of its docblock (skein-std's sources; the
 * extension's from its stubs) and the review's flags (FLAGS below). Writes the listing below the marker line of the document.
 *   php -d extension=tokenizer -d extension=buffers.so -d extension=skein.so tools/api-inventory.php
 */
$root = dirname(__DIR__);
$std = "$root/bindings/php/skein-std";
$doc = "$root/docs/design/api-inventory.md";
$argv = [null, $std, "$root/bindings/php/skein.stub.php", "$root/bindings/php/ops.stub.php"];
$FLAGS = require __DIR__ . '/api-inventory-flags.php';
$docs = [];
/* docblocks of a PHP file by symbol: "Ns\Class", "Ns\Class::method", "Ns\Class::$prop", "Ns\Class::CONST", "Ns\func" */
function file_docs(string $file, array &$docs): void
{
    $t = token_get_all(file_get_contents($file));
    $ns = ''; $cls = null; $depth = 0; $clsDepth = -1; $doc = null; $n = count($t);
    for ($i = 0; $i < $n; $i++) {
        $k = $t[$i];
        if (is_string($k)) {
            if ($k === '{') $depth++;
            elseif ($k === '}') { $depth--; if ($cls !== null && $depth === $clsDepth) $cls = null; }
            elseif ($k === ';' || $k === '=') ; 
            continue;
        }
        [$id, $txt] = $k;
        if ($id === T_CURLY_OPEN || $id === T_DOLLAR_OPEN_CURLY_BRACES) { $depth++; continue; }
        if ($id === T_DOC_COMMENT) { $doc = $txt; continue; }
        if ($id === T_NAMESPACE) { $ns = ''; for ($i++; $i < $n && $t[$i] !== ';' && $t[$i] !== '{'; $i++) if (is_array($t[$i]) && in_array($t[$i][0], [T_NAME_QUALIFIED, T_STRING], true)) $ns = $t[$i][1]; if ($t[$i] === '{') $depth++; continue; }
        if (in_array($id, [T_CLASS, T_INTERFACE, T_TRAIT, T_ENUM], true)) {
            if ($i > 0 && is_array($t[$i - 1]) && $t[$i - 1][0] === T_DOUBLE_COLON) continue;
            for ($j = $i + 1; $j < $n && !(is_array($t[$j]) && $t[$j][0] === T_STRING); $j++);
            if ($j < $n && ($t[$j - 1] === '(' || (is_array($t[$i+1]) && $t[$i+1][0]===T_WHITESPACE && $t[$i+2]==='('))) { continue; }
            $cls = ($ns ? "$ns\\" : '') . $t[$j][1]; $clsDepth = $depth;
            if ($doc) $docs[$cls] = $doc; $doc = null; $i = $j; continue;
        }
        if ($id === T_FUNCTION) {
            for ($j = $i + 1; $j < $n && !(is_array($t[$j]) && $t[$j][0] === T_STRING); $j++) if ($t[$j] === '(') break;
            if ($j < $n && is_array($t[$j])) {
                $key = $cls !== null && $depth === $clsDepth + 1 ? "$cls::" . $t[$j][1] : (($ns ? "$ns\\" : '') . $t[$j][1]);
                if ($doc && ($cls === null || $depth === $clsDepth + 1)) $docs[$key] ??= $doc;
            }
            $doc = null; continue;
        }
        if ($id === T_VARIABLE && $cls !== null && $depth === $clsDepth + 1 && $doc) { $docs["$cls::" . $txt] ??= $doc; $doc = null; continue; }
        if ($id === T_CONST && $cls !== null) { for ($j = $i + 1; $j < $n && !(is_array($t[$j]) && $t[$j][0] === T_STRING); $j++); if ($doc) $docs["$cls::" . $t[$j][1]] ??= $doc; $doc = null; continue; }
        if ($id === T_CASE && $cls !== null) { for ($j = $i + 1; $j < $n && !(is_array($t[$j]) && $t[$j][0] === T_STRING); $j++); if ($doc) $docs["$cls::" . $t[$j][1]] ??= $doc; $doc = null; continue; }
        if (!in_array($id, [T_WHITESPACE, T_COMMENT, T_FINAL, T_ABSTRACT, T_READONLY, T_PUBLIC, T_PROTECTED, T_PRIVATE, T_STATIC, T_ATTRIBUTE, T_STRING, T_NAME_QUALIFIED, T_NAME_FULLY_QUALIFIED, T_ARRAY, T_CALLABLE, T_NS_SEPARATOR], true) && $id !== T_CONST) $doc = $doc;
    }
}
foreach (array_slice($argv, 2) as $f) file_docs($f, $docs);
require "$std/vendor/autoload.php";
$files = [];
foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator("$std/src")) as $f) if ($f->getExtension() === 'php') $files[] = $f->getPathname();
sort($files);
foreach ($files as $f) { require_once $f; file_docs($f, $docs); }

function flagged(string $what, string $key): string
{
    global $FLAGS;
    return isset($FLAGS[$key]) ? "$what **Flag:** " . str_replace('|', '\\|', $FLAGS[$key]) : $what;
}

function line(?string $doc): string
{
    if (!$doc) return '—';
    $s = preg_replace('~^/\*\*|\*/$~', '', $doc);
    $s = preg_replace('~^\s*\* ?~m', '', $s);
    $s = trim(preg_replace('~\s+~', ' ', preg_replace('~@\w+.*~s', '', $s)));
    if ($s === '') return '—';
    if (preg_match('~^(.{20,}?\.)(\s|$)~', $s, $m) && strlen($m[1]) <= 240) $s = $m[1];
    elseif (strlen($s) > 240) $s = substr($s, 0, 237) . '...';
    return str_replace('|', '\|', $s);
}
function ty(?ReflectionType $t): string { return $t === null ? '' : str_replace('Skein\\', '', (string)$t); }
function sig(ReflectionFunctionAbstract $f): string
{
    $ps = [];
    foreach ($f->getParameters() as $p) {
        $s = trim(ty($p->getType()) . ' ' . ($p->isVariadic() ? '...' : '') . ($p->isPassedByReference() ? '&' : '') . '$' . $p->getName());
        if ($p->isDefaultValueAvailable()) {
            try { $d = $p->isDefaultValueConstant() ? preg_replace('~^.*\\\\~', '', $p->getDefaultValueConstantName()) : var_export($p->getDefaultValue(), true); }
            catch (Throwable) { $d = '?'; }
            if (is_string($d)) $d = preg_replace(['~^NULL$~', "~array \(\s*\)~", '~\s+~'], ['null', '[]', ' '], $d);
            $s .= " = $d";
        } elseif ($p->isOptional() && !$p->isVariadic()) $s .= ' = …';
        $ps[] = $s;
    }
    $r = $f->hasReturnType() ? ': ' . ty($f->getReturnType()) : ($f->hasTentativeReturnType() ? ': ' . ty($f->getTentativeReturnType()) : '');
    return $f->getName() . '(' . implode(', ', $ps) . ')' . $r;
}
$byNs = [];
foreach ([...get_declared_classes(), ...get_declared_interfaces(), ...get_declared_traits()] as $c) {
    $r = new ReflectionClass($c);
    if (!str_starts_with($c, 'Skein\\') || $r->isAnonymous()) continue;
    if ($r->isInternal() && $r->getExtensionName() !== 'skein') continue;
    $byNs[$r->getNamespaceName()]['classes'][$r->getShortName()] = $r;
}
foreach ([...array_keys((new ReflectionExtension('skein'))->getFunctions()), ...get_defined_functions()['user']] as $f) {
    $r = new ReflectionFunction($f);
    if (!str_starts_with(strtolower($r->getName()), 'skein\\')) continue;
    $byNs[$r->getNamespaceName()]['functions'][$r->getShortName()] = $r;
}
ksort($byNs, SORT_STRING | SORT_FLAG_CASE);
$out = [];
foreach ($byNs as $ns => $g) {
    $out[] = "## `$ns`\n";
    if (!empty($g['functions'])) {
        ksort($g['functions']);
        $out[] = "### Functions\n";
        $out[] = "| function | what it does | from |\n|---|---|---|";
        foreach ($g['functions'] as $n => $f) $out[] = '| `' . str_replace('|', '\|', sig($f)) . '` | ' . flagged(line($f->getDocComment() ?: ($docs[$f->getName()] ?? $docs[$ns . '\\' . $f->getShortName()] ?? null)), $f->getName()) . ' | ' . ($f->isInternal() ? 'ext' : 'std: ' . str_replace("$std/", '', $f->getFileName())) . ' |';
        $out[] = '';
    }
    if (!empty($g['classes'])) {
        ksort($g['classes'], SORT_STRING | SORT_FLAG_CASE);
        foreach ($g['classes'] as $n => $r) {
            $c = $r->getName();
            $kind = $r->isEnum() ? 'enum' : ($r->isInterface() ? 'interface' : ($r->isTrait() ? 'trait' : trim(($r->isFinal() ? 'final ' : '') . ($r->isAbstract() ? 'abstract ' : '') . 'class')));
            $ext = $r->getParentClass() ? ' extends `' . str_replace('Skein\\', '', $r->getParentClass()->getName()) . '`' : '';
            $impl = array_values(array_diff($r->getInterfaceNames(), $r->getParentClass() ? $r->getParentClass()->getInterfaceNames() : [], ['UnitEnum', 'BackedEnum', 'Stringable']));
            $ext .= $impl ? ' implements ' . implode(', ', array_map(fn($i) => '`' . str_replace(['Skein\\', 'Buffers\\'], '', $i) . '`', $impl)) : '';
            $out[] = "### $kind `$n`$ext\n";
            $out[] = flagged(line($r->getDocComment() ?: ($docs[$c] ?? null)), $c) . ' *(' . ($r->isInternal() ? 'ext' : 'std: ' . str_replace("$std/", '', $r->getFileName())) . ")*\n";
            $rows = [];
            if ($r->isEnum()) foreach ((new ReflectionEnum($c))->getCases() as $k) $rows[] = '| case | `' . $k->getName() . ($k instanceof ReflectionEnumBackedCase ? ' = ' . var_export($k->getBackingValue(), true) : '') . '` | ' . line($k->getDocComment() ?: ($docs["$c::" . $k->getName()] ?? null)) . ' |';
            foreach ($r->getReflectionConstants(ReflectionClassConstant::IS_PUBLIC) as $k) {
                if ($k->getDeclaringClass()->getName() !== $c || $k->isEnumCase()) continue;
                $rows[] = '| const | `' . $k->getName() . ' = ' . str_replace('|', '\|', preg_replace('~\s+~', ' ', var_export($k->getValue(), true))) . '` | ' . line($k->getDocComment() ?: ($docs["$c::" . $k->getName()] ?? null)) . ' |';
            }
            foreach ($r->getProperties(ReflectionProperty::IS_PUBLIC) as $p) {
                if ($p->getDeclaringClass()->getName() !== $c) continue;
                $rows[] = '| ' . ($p->isStatic() ? 'static ' : '') . 'property | `' . ($p->isReadOnly() ? 'readonly ' : '') . (method_exists($p, 'hasHooks') && $p->hasHooks() ? 'virtual ' : '') . str_replace('|', '\|', ty($p->getType())) . ' $' . $p->getName() . '` | ' . flagged(line($p->getDocComment() ?: ($docs["$c::$" . $p->getName()] ?? null)), "$c::$" . $p->getName()) . ' |';
            }
            foreach ($r->getMethods(ReflectionMethod::IS_PUBLIC) as $m) {
                if ($m->getDeclaringClass()->getName() !== $c) continue;
                $rows[] = '| ' . ($m->isStatic() ? 'static ' : '') . ($m->isAbstract() && !$r->isInterface() ? 'abstract ' : '') . 'method | `' . str_replace('|', '\|', sig($m)) . '` | ' . flagged((($d = $m->getDocComment() ?: ($docs["$c::" . $m->getName()] ?? null)) || $m->getName() !== '__construct' ? line($d) : '(the class)'), "$c::" . $m->getName()) . ' |';
            }
            if ($rows) { $out[] = "| kind | member | what it does |\n|---|---|---|"; array_push($out, ...$rows); $out[] = ''; }
        }
    }
}
foreach (array_keys($FLAGS) as $k) {   /* (a flag on nothing: a symbol renamed or gone) */
    $hit = false;
    foreach ($out as $l) if (str_contains($l, '**Flag:** ' . str_replace('|', '\\|', $FLAGS[$k]))) { $hit = true; break; }
    if (!$hit) fwrite(STDERR, "flag on no symbol: $k\n");
}
$text = file_get_contents($doc);
$mark = "<!-- the listing below is written by tools/api-inventory.php -->\n";
$at = strpos($text, $mark);
if ($at === false) exit("no marker line in $doc\n");
file_put_contents($doc, substr($text, 0, $at + strlen($mark)) . "\n" . implode("\n", $out) . "\n");
echo 'listed ', count($byNs), " namespaces\n";
