--TEST--
save(): a graph becomes a model that load() reads back; imported models, composites and opaque nodes too
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};
use Skein\{Add, Exp, FloorDivide, Less, MatMul, Maximum, Mul, Prod, Sum, Where};

function EE(callable $f): string { return str_replace(sys_get_temp_dir(), 'TMP', E($f)); }
$file = tempnam(sys_get_temp_dir(), 'bo') . '.onnx';

$x = new Input('x', DType::Float32, [null, 4]);
$n = new Input('n', DType::Int64, [null]);
$w = T(DType::Float32, [4, 3], range(1, 12));
$h = new Maximum(add_(new MatMul($x, $w), 0.5), 0.0);
function add_($a, $b) { return new Add($a, $b); }
$g = new Graph(['h' => $h, 'rows' => new Sum($h, axis: 1), 'm' => new Where(new Less($n, 3), new Mul($n, 2), new FloorDivide($n, 2))]);
var_dump(Skein\onnx\save($g, $file));
echo filesize($file) > 100 ? "written\n" : "empty\n";

// the saved model is an ordinary model: load it and compare with the reference backend
$m = Skein\onnx\load($file);
echo implode(',', array_keys($m->inputs)), ' | ', implode(',', array_keys($m->outputs)), "\n";
echo $m->inputs['x']->dtype->name, shape($m->inputs['x']), ' ', $m->inputs['n']->dtype->name, shape($m->inputs['n']), "\n";
$in = ['x' => T(DType::Float32, [2, 4], [0, 1, 2, 3, 4, 5, 6, 7]), 'n' => T(DType::Int64, [4], [1, 5, -7, 3])];
$a = (new Skein\Project(backend: 'reference'))->compute($g, $in);
$b = $m->compute($in);
foreach (array_keys($m->outputs) as $k => $name) echo $name, ' ', S($a[$k]) === S($b[$k]) ? 'same' : 'DIFFERENT', ' ', S($b[$k]), "\n";

// captured scalars and graphs of one operation
$s = new Input('s', DType::Float32, []);
$g2 = new Graph(['y' => new Exp(new Mul($s, 3))]);
Skein\onnx\save($g2, $file);
$m2 = Skein\onnx\load($file);
$r2 = (new Skein\Project(backend: 'reference'))->compute($g2, ['s' => T(DType::Float32, [], [1.0])])[0];
echo SN($m2->compute(['s' => T(DType::Float32, [], [1.0])])[0], $r2), ' ', S($r2), "\n";   // (the default project's device rounds exp its way: within 1e-5 of the reference)

// an imported model is Expressions: it can be saved again, composites as the operators they were
$models = __DIR__ . '/models/ops/';
foreach (['gqa_decode', 'rotary_interleaved', 'simplified_layernorm', 'net', 'conv', 'opaque_det'] as $name) {
    $imp = Skein\onnx\load($models . $name . '.onnx');
    Skein\onnx\save($imp, $file);
    $again = Skein\onnx\load($file);
    $spec = json_decode(file_get_contents($models . $name . '.json'), true);
    $ins = [];
    foreach ($spec['inputs'] as $k => $s) {
        if (!isset($imp->inputs[$k])) continue;
        $pk = ['float32' => 'f', 'int64' => 'q', 'int32' => 'l'][$s['dtype']];
        $dt = ['float32' => DType::Float32, 'int64' => DType::Int64, 'int32' => DType::Int32][$s['dtype']];
        $ins[$k] = Buffers\Buffer::fromString(pack($pk . '*', ...$s['data']))->view($dt, $s['shape']);
    }
    if ($spec['opaque']) { echo "$name: saved and loaded again, outputs ", implode(',', array_keys($again->outputs)), " (an opaque node: no backend runs it)\n"; continue; }
    $a = $imp->compute($ins);
    $b = $again->compute($ins);
    $same = true;
    foreach ($a as $i => $t) $same = $same && S($t) === S($b[$i]);
    echo $name, ': saved and loaded again, ', $same ? 'same results' : 'DIFFERENT', "\n";
}

// errors
echo EE(fn() => Skein\onnx\save(new Graph(['r' => new Prod(new Input('p', DType::Int32, [3]))]), $file)), "\n";
echo EE(fn() => Skein\onnx\save(new Graph(['_r' => new Exp($x)]), $file)), "\n";
echo EE(fn() => Skein\onnx\save(new Graph(['x' => $x]), $file)), "\n";
echo EE(fn() => Skein\onnx\save($g2, '/nonexistent-dir/model.onnx')), "\n";
unlink($file);
--EXPECT--
NULL
written
x,n | h,rows,m
Float32[?,4] Int64[?]
h same Float32[[48.5,54.5,60.5],[136.5,158.5,180.5]]
rows same Float32[163.5,475.5]
m same Int64[2,2,-14,1]
Float3220.08553695678711 Float3220.08553695678711
gqa_decode: saved and loaded again, same results
rotary_interleaved: saved and loaded again, same results
simplified_layernorm: saved and loaded again, same results
net: saved and loaded again, same results
conv: saved and loaded again, same results
opaque_det: saved and loaded again, outputs c (an opaque node: no backend runs it)
RuntimeException: save(): cannot be written as ONNX: integer prod (an overflow must wrap, ONNX Runtime saturates)
ValueError: save(): the output name '_r' starts with an underscore, which is reserved
ValueError: save(): the output 'x' has the name of an input; a model cannot have both
RuntimeException: save(): cannot open '/nonexistent-dir/model.onnx' for writing
