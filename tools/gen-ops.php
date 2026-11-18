<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The operation classes of php-skein (Skein\MatMul, Skein\Add, ... Skein\Scan: one class per operation), generated from the operation table
 * (Skein\op_schema(): the docs, the names of the results) and the builders' declarations in bindings/php/builders.stub.php (their typed
 * parameters: a class's constructor takes exactly its builder's arguments). An operation of one result gets a class whose object is that
 * node; an operation of several (its builder returns an array) one whose object is the first result and whose properties name each; control
 * flow's results come in groups keyed as the caller's arrays. Writes bindings/php/ops.stub.php (the classes and their docblocks; gen_stub.php
 * makes ops_arginfo.h of it) and bindings/php/ops_gen.h (the table the extension registers them from).
 *
 *   php -d extension=buffers.so -d extension=skein.so tools/gen-ops.php           write them (then: tools/gen-arginfo.sh path/to/gen_stub.php, not stock gen_stub.php: see there)
 *   php -d extension=buffers.so -d extension=skein.so tools/gen-ops.php --check   exit 1 if the files in the tree are not what it writes
 */

$dir = __DIR__ . '/../bindings/php';

/* settings with fixed values: PHP enums (operation.parameter => enum, its cases) */
$enums = [
    'Precision' => ['doc' => "The precision of Float32 products (PyTorch's levels): medium (the default), high, highest", 'cases' => ['Medium' => 'medium', 'High' => 'high', 'Highest' => 'highest']],
    'Reduction' => ['doc' => 'How per-element losses become the result: their mean, their sum, or every one', 'cases' => ['Mean' => 'mean', 'Sum' => 'sum', 'None' => 'none']],
];
$enumOf = ['matmul.precision' => 'Precision', 'cross_entropy.reduction' => 'Reduction', 'cross_entropy_grad.reduction' => 'Reduction'];
/* class names that are not the Op case's */
$names = ['matmul' => 'MatMul', 'matmul_nbits' => 'MatMulNbits'];
/* operations whose operands take no plain numbers (a matrix product of a number is not one) */
$noScalars = ['matmul'];

/* control flow: the groups of results its builder gives (keyed as the caller's arrays) */
$groups = ['scan' => ['carries', 'values'], 'while_loop' => ['carries'], 'cond' => ['results'], 'custom_vjp' => ['results']];
$groupDoc = [
    'carries' => 'the final carries, under the keys of $init',
    'values' => 'the values stacked over the iterations ([$length, ...]), under the keys the body gave them',
    'results' => 'the results under the keys the callable returned them (one Expression: key 0)',
];

/* the builders (not functions of PHP: declarations only), loaded under a namespace of their own for reflection; their docblocks: the doc of an
 * operation the table has none for */
$src = file_get_contents("$dir/builders.stub.php");
$fdoc = [];
preg_match_all('~/\*\*(.*?)\*/\s*function (\w+)\(~s', $src, $mm, PREG_SET_ORDER);
foreach ($mm as $m) $fdoc[$m[2]] = trim(preg_replace('~\s*\n\s*\*\s?~', ' ', $m[1]));
eval('?>' . preg_replace('~^namespace Skein;~m', "namespace Skein\\__builders;\nuse Skein\\Expression;", $src, 1));

$camel = fn(string $s) => lcfirst(str_replace(' ', '', ucwords(str_replace('_', ' ', $s))));
$classes = [];
foreach (Skein\Op::cases() as $case) {
    $op = $case->value;
    $fn = "Skein\\__builders\\$op";
    if (!function_exists($fn)) continue;
    $rf = new ReflectionFunction($fn);
    $schema = Skein\op_schema($op);
    $ret = (string)$rf->getReturnType();
    $results = $ret === 'array' && !isset($groups[$op]) ? array_map($camel, $schema['outputs']) : [];
    $operandNames = array_column($schema['operands'], 'name');
    $params = [];
    $holes = 0;
    foreach ($rf->getParameters() as $i => $p) {
        $type = (string)$p->getType();
        $isOperand = str_contains($type, 'Buffers\TensorAggregate') && !$p->isVariadic() && !isset($groups[$op]);
        $enum = $enumOf["$op.{$p->getName()}"] ?? null;
        if ($enum) $type = ($p->allowsNull() ? '?' : '') . $enum;
        elseif ($isOperand) {
            $parts = explode('|', ltrim($type, '?'));
            if (in_array($op, $noScalars, true)) $parts = array_values(array_diff($parts, ['int', 'float', 'bool']));
            if (!$p->isOptional() && !$p->allowsNull()) { $parts[] = 'string'; $parts[] = 'null'; $holes |= 1 << $i; }   /* (a required operand: null or a name is a hole;
                                                                                                                   * one that takes null, null: none) */
            elseif ($p->allowsNull() && !in_array('null', $parts, true)) $parts[] = 'null';
            $type = implode('|', array_map(fn($t) => ($t[0] >= 'A' && $t[0] <= 'Z') || str_contains($t, '\\') ? '\\' . ltrim($t, '\\') : $t, array_unique($parts)));
        } else {
            $type = implode('|', array_map(fn($t) => str_contains($t, '\\') ? '\\' . ltrim($t, '?\\') : $t, explode('|', $type)));
            if ($p->allowsNull() && $type[0] !== '?' && !str_contains($type, '|') && $type !== 'mixed' && $type !== 'null') $type = "?$type";
        }
        $default = '';
        if ($p->isOptional()) {
            $v = $p->getDefaultValue();
            $default = ' = ' . ($enum && $v !== null ? "$enum::" . array_search($v, $enums[$enum]['cases'], true) : var_export($v, true));
            $default = str_replace(['NULL', 'true', 'false'], ['null', 'true', 'false'], $default);
        }
        $doc = '';
        foreach ($schema['operands'] as $o) if ($o['name'] === $p->getName() && !empty($o['doc'])) $doc = $o['doc'];
        foreach ($schema['attributes'] as $a) if ($a['name'] === $p->getName() && !empty($a['doc'])) $doc = $a['doc'];
        $params[] = ['name' => $p->getName(), 'type' => $type, 'default' => $default, 'doc' => $doc, 'hole' => (bool)($holes & (1 << $i))];
    }
    $classes[] = ['op' => $op, 'case' => $case->name, 'class' => $names[$op] ?? $case->name, 'params' => $params, 'holes' => $holes, 'schema' => $schema,
        'results' => $results, 'groups' => $groups[$op] ?? []];
}

/* ---- ops.stub.php ---- */
$wrap = function (string $text, string $indent): string {
    $out = [];
    foreach (explode("\n", wordwrap($text, 140 - strlen($indent), "\n", true)) as $l) $out[] = rtrim("$indent * $l");
    return implode("\n", $out);
};
$stub = "<?php // SPDX-License-Identifier: MIT OR Apache-2.0\n\n/**\n * @generate-function-entries\n * @generate-legacy-arginfo 80300\n */\n\n/* generated by tools/gen-ops.php from the operation table: do not edit */\n\nnamespace Skein;\n\n";
foreach ($enums as $e => $d) {
    $stub .= "/**\n" . $wrap($d['doc'], '') . "\n */\nenum $e: string\n{\n";
    foreach ($d['cases'] as $c => $v) $stub .= "    case $c = '$v';\n";
    $stub .= "}\n\n";
}
foreach ($classes as $c) {
    $s = $c['schema'];
    $doc = $s['doc'] !== '' ? $s['doc'] : ($fdoc[$c['op']] ?? "The operation {$c['op']}");
    $doc = ucfirst(rtrim(trim($doc), '.')) . '.';
    $lines = [$doc, '', "One operation: \$e->op is Op::{$c['case']}; every node of it Skein makes (gradients, ONNX imports, decompositions) is an object of this class."];
    if ($c['results']) $lines[] = 'Its results: ' . implode(', ', array_map(fn($r) => "->$r", $c['results'])) . " (each an object of this class; \$results has them all by name). The object is the first, ->{$c['results'][0]}.";
    if ($c['groups']) $lines[] = 'Its results: ' . implode('; ', array_map(fn($g) => "->$g, " . $groupDoc[$g], $c['groups'])) . (in_array('values', $c['groups'], true) ? '. The object is the first stacked value when the body gives values, else the first carry.' : '. The object is the first of them.');
    if ($c['holes']) $lines[] = 'An operand given as null or a name (a string) is a hole: an Input of that name (null: the operand\'s own name, ' . implode(', ', array_column(array_filter($c['params'], fn($p) => $p['hole']), 'name')) . ').';
    if (!empty($s['contract'])) $lines[] = "Numerics: {$s['contract']}";
    if (!empty($s['gradient'])) $lines[] = "Gradient: {$s['gradient']}";
    $stub .= "/**\n";
    foreach ($lines as $l) $stub .= ($l === '' ? " *" : $wrap($l, '')) . "\n";
    foreach ($c['params'] as $p) if ($p['doc'] !== '') $stub .= $wrap("@param {$p['type']} \${$p['name']} {$p['doc']}", '') . "\n";
    foreach ($c['results'] as $k => $r) $stub .= $wrap("@property-read Expression \$$r result $k ('{$s['outputs'][$k]}' of the operation table)", '') . "\n";
    foreach ($c['groups'] as $g) if ($g !== 'results') $stub .= $wrap("@property-read array<string|int, Expression> \$$g {$groupDoc[$g]}", '') . "\n";
    $stub .= " */\nfinal class {$c['class']} extends Operation\n{\n";
    $sig = implode(', ', array_map(fn($p) => "{$p['type']} \${$p['name']}{$p['default']}", $c['params']));
    $stub .= "    public function __construct($sig) {}\n}\n\n";
}
$stub = rtrim($stub) . "\n";

/* ---- ops_gen.h ---- */
$h = "// SPDX-License-Identifier: MIT OR Apache-2.0\n/* generated by tools/gen-ops.php from the operation table: do not edit. The operation classes (ops.stub.php, ops_arginfo.h): each\n"
    . " * constructor is ps_op_construct() with its row of ps_op_classes, which runs the builder (fn.c, builders.stub.php) */\n";
foreach ($classes as $c) $h .= "ZEND_FUNCTION(Skein_{$c['op']});\n";
foreach ($classes as $i => $c) $h .= "ZEND_METHOD(Skein_{$c['class']}, __construct) { ps_op_construct(INTERNAL_FUNCTION_PARAM_PASSTHRU, $i); }\n";
$h .= "\n#include \"ops_arginfo.h\"\n\n";
$list = fn(array $l) => '{ ' . implode(', ', array_map(fn($v) => "\"$v\"", $l)) . ', NULL }';
foreach ($classes as $c) {
    if ($c['results']) $h .= "static const char *const ps_results_{$c['class']}[] = " . $list($c['results']) . ";\n";
    if ($c['groups']) $h .= "static const char *const ps_groups_{$c['class']}[] = " . $list($c['groups']) . ";\n";
}
$h .= "\nconst ps_op_class ps_op_classes[] = {\n";
foreach ($classes as $c) $h .= sprintf("\t{ \"Skein\\\\%s\", PS_OP_%s, zif_Skein_%s, 0x%xu, class_Skein_%s_methods, %s, %s },\n", $c['class'], $c['case'], $c['op'], $c['holes'], $c['class'],
    $c['results'] ? "ps_results_{$c['class']}" : 'NULL', $c['groups'] ? "ps_groups_{$c['class']}" : 'NULL');
$h .= "};\nconst size_t ps_nop_classes = sizeof ps_op_classes / sizeof *ps_op_classes;\n\n";
$h .= "const ps_op_enum ps_op_enums[] = {\n";
foreach ($enums as $e => $d) $h .= sprintf("\t{ \"Skein\\\\%s\", { %s, NULL }, { %s, NULL } },\n", $e,
    implode(', ', array_map(fn($k) => "\"$k\"", array_keys($d['cases']))), implode(', ', array_map(fn($v) => "\"$v\"", $d['cases'])));
$h .= "};\nconst size_t ps_nop_enums = " . count($enums) . ";\n";

$files = ["$dir/ops.stub.php" => $stub, "$dir/ops_gen.h" => $h];
if (in_array('--check', $argv, true)) {
    $bad = [];
    foreach ($files as $f => $want) if (!is_file($f) || file_get_contents($f) !== $want) $bad[] = basename($f);
    $arg = @file_get_contents("$dir/ops_arginfo.h");
    if (!$arg || !preg_match('/Stub hash: ([0-9a-f]{40})/', $arg, $m) || $m[1] !== sha1(str_replace("\r\n", "\n", $stub))) $bad[] = 'ops_arginfo.h';
    if ($bad) { fwrite(STDERR, 'not current: ' . implode(', ', $bad) . " (run tools/gen-ops.php, then tools/gen-arginfo.sh)\n"); exit(1); }
    echo count($classes) . " operation classes, current\n";
    exit(0);
}
foreach ($files as $f => $c) file_put_contents($f, $c);
echo count($classes) . " operation classes written\n";
