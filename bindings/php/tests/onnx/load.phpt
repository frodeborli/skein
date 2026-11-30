--TEST--
load(): an ONNX file imported as Expressions; outputs compose with primitives; withInputs binds weights; errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\Graph;
use Skein\{Exp, Mul};

function EE(callable $f): string { return str_replace(__DIR__, 'DIR', E($f)); }

$g = Skein\onnx\load(__DIR__ . '/models/A.onnx');
echo implode(',', array_keys($g->inputs)), ' | ', implode(',', array_keys($g->outputs)), "\n";
echo $g->inputs['x']->dtype->name, ' ', shape($g->inputs['x']), ' ', $g->outputs['y']->dtype->name, ' ', shape($g->outputs['y']), ' ', shape($g->outputs['s']), "\n";
$x = T(DType::Float32, [2, 4], [1, 2, 3, 4, -1, -2, -3, -4]);
[$y, $s] = $g->compute(['x' => $x]);
$ref = new Skein\Project(backend: 'reference');   // (the default project's device rounds exp and the sums its way: compared within 1e-5 to the reference)
[$ry, $rs] = $ref->compute($g, ['x' => $x]);
echo SN($y, $ry), "\n", SN($s, $rs), "\n";
// a different batch size: the symbolic dimension
echo shape($g->compute(['x' => T(DType::Float32, [5, 4], array_fill(0, 20, 1.0))])[0]), "\n";
// outputs are ordinary Expressions: they compose with primitives, in one graph
$c = new Graph(['e' => new Exp($g->outputs['y']), 's2' => new Mul($g->outputs['s'], 2)]);
[$e, $s2] = $c->compute(['x' => $x]);
[$re, $rs2] = $ref->compute($c, ['x' => $x]);
echo SN($e, $re), "\n", SN($s2, $rs2), "\n";
// binding an input
$gb = $g->withInputs(['x' => $x]);
echo count($gb->inputs), ' ', SN($gb->compute([])[1], $rs), "\n";
// a non-contiguous input is copied
echo S($g->compute(['x' => T(DType::Float32, [4, 2], [1, -1, 2, -2, 3, -3, 4, -4])->buffer->view(DType::Float32, [2, 4], [1, 2])])[1]), "\n";
// the model is Expressions: any backend runs it (here the reference backend)
echo json_encode(array_map(fn($t) => $t->jsonSerialize(), (new Skein\Project(backend: 'reference'))->compute($g, ['x' => $x]))), "\n";
// it can be inspected: the nodes of the model are primitives
$names = [];
for ($e = $g->outputs['s']; $e->op !== Skein\Op::Input; $e = $e->operands[0]) $names[] = $e->op->name . json_encode($e->attributes);
echo implode(' <- ', $names), ' <- ', $e->op->name, ' ', json_encode($e->attributes), "\n";

// weights as inputs: bound with withInputs(), a Python scalar takes the dtype of the input
$b = Skein\onnx\load(__DIR__ . '/models/B.onnx');
echo implode(',', array_keys($b->inputs)), "\n";
$bound = $b->withInputs(['emb' => T(DType::Float32, [10, 5], range(0, 49)), 'scale' => 0.5]);
echo implode(',', array_keys($bound->inputs)), ' ', S($bound->compute(['ids' => T(DType::Int64, [3], [9, 0, 4])])[0]), "\n";
// errors
echo EE(fn() => $bound->compute(['ids' => T(DType::Int32, [1], [1])])), "\n";
echo EE(fn() => $bound->compute(['ids' => T(DType::Int64, [1, 1], [1])])), "\n";
echo OOR(EE(fn() => $bound->compute(['ids' => T(DType::Int64, [1], [10])]))), "\n";
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/missing.onnx')), "\n";
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/not_a_model.txt')), "\n";
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/A.onnx', ['providers' => ['cuda']])), "\n";
--EXPECT--
x | y,s
Float32 [?,4] Float32 [?,3] [?]
Float32[[7.856132507324219,0.0,0.0],[0.0,2.5855679512023926,2.9641075134277344]]
Float32[7.856132507324219,5.549675464630127]
[5,3]
Float32[[2581.51708984375,1.0,1.0],[1.0,13.270824432373047,19.37740135192871]]
Float32[15.712265014648438,11.099350929260254]
0 Float32[7.856132507324219,5.549675464630127]
Float32[7.856132507324219,5.549675464630127]
[[[7.856132507324219,0,0],[0,2.5855679512023926,2.9641075134277344]],[7.856132507324219,5.549675464630127]]
Sum{"axis":[1],"keepdims":false} <- Maximum[] <- Add[] <- Matmul[] <- Input {"dims":["batch",4]}
emb,ids,scale
ids Float32[[22.5,23.0,23.5,24.0,24.5],[0.0,0.5,1.0,1.5,2.0],[10.0,10.5,11.0,11.5,12.0]]
ValueError: Input 'ids' must be Int64, got Int32
ValueError: Input 'ids' must have shape [?], got [1, 1]
ValueError: an index out of range
RuntimeException: Cannot read the ONNX model 'DIR/models/missing.onnx'
RuntimeException: 'DIR/models/not_a_model.txt' is not an ONNX model (no graph found)
ValueError: Skein\onnx\load(): Argument #2 ($options) has an option 'providers': the importer's are 'fold' and 'kv_cache'
