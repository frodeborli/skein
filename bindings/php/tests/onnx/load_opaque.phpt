--TEST--
load() with import false: the whole model as one opaque external node of the onnxruntime backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\Graph;
use function Skein\{exp, mul};

function EE(callable $f): string { return str_replace(__DIR__, 'DIR', E($f)); }

$g = Skein\onnx\load(__DIR__ . '/models/A.onnx', ['cpu'], ['import' => false]);
echo implode(',', array_keys($g->inputs)), ' | ', implode(',', array_keys($g->outputs)), "\n";
echo $g->inputs['x']->dtype->name, ' ', shape($g->inputs['x']), ' ', $g->outputs['y']->dtype->name, ' ', shape($g->outputs['y']), ' ', shape($g->outputs['s']), "\n";
$x = T(DType::Float32, [2, 4], [1, 2, 3, 4, -1, -2, -3, -4]);
[$y, $s] = $g->compute(['x' => $x]);
echo S($y), "\n", S($s), "\n";
// a different batch size: the symbolic dimension
echo shape($g->compute(['x' => T(DType::Float32, [5, 4], array_fill(0, 20, 1.0))])[0]), "\n";
// outputs are ordinary Expressions: they compose with primitives, in one graph
$c = new Graph(['e' => exp($g->outputs['y']), 's2' => mul($g->outputs['s'], 2)]);
[$e, $s2] = $c->compute(['x' => $x]);
echo S($e), "\n", S($s2), "\n";
// binding an input
$gb = $g->withInputs(['x' => $x]);
echo count($gb->inputs), ' ', S($gb->compute([])[1]), "\n";
// a non-contiguous input is copied
echo S($g->compute(['x' => T(DType::Float32, [4, 2], [1, -1, 2, -2, 3, -3, 4, -4])->buffer->view(DType::Float32, [2, 4], [1, 2])])[1]), "\n";
// the reference backend cannot run a model
echo EE(fn() => $g->withBackend('reference')->compute(['x' => $x])), "\n";
echo EE(fn() => $g->withBackend('onnxruntime', ['threads' => 1, 'optimization' => 'disabled'])->compute(['x' => $x])[1]), "\n";

// weights as inputs: bound with withInputs(), a Python scalar takes the dtype of the input
$b = Skein\onnx\load(__DIR__ . '/models/B.onnx', ['cpu'], ['import' => false]);
echo implode(',', array_keys($b->inputs)), "\n";
$bound = $b->withInputs(['emb' => T(DType::Float32, [10, 5], range(0, 49)), 'scale' => 0.5]);
echo implode(',', array_keys($bound->inputs)), ' ', S($bound->compute(['ids' => T(DType::Int64, [3], [9, 0, 4])])[0]), "\n";
// errors
echo EE(fn() => $bound->compute(['ids' => T(DType::Int32, [1], [1])])), "\n";
echo EE(fn() => $bound->compute(['ids' => T(DType::Int64, [1, 1], [1])])), "\n";
echo strtok(EE(fn() => $bound->compute(['ids' => T(DType::Int64, [1], [10])])), ':'), "\n";   // ONNX Runtime words the rest
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/missing.onnx', ['cpu'], ['import' => false])), "\n";
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/not_a_model.txt', ['cpu'], ['import' => false])), "\n";
echo EE(fn() => Skein\onnx\load(__DIR__ . '/models/A.onnx', ['tpu'], ['import' => false])), "\n";
--EXPECT--
x | y,s
Float32 [?,4] Float32 [?,3] [?]
Float32[[7.856131553649902,0.0,0.0],[0.0,2.5855679512023926,2.9641075134277344]]
Float32[7.856131553649902,5.549675464630127]
[5,3]
Float32[[2581.5146484375,1.0,1.0],[1.0,13.270824432373047,19.37740135192871]]
Float32[15.712263107299805,11.099350929260254]
0 Float32[7.856131553649902,5.549675464630127]
Float32[7.856131553649902,5.549675464630127]
ValueError: Backend 'reference' cannot run this graph: it contains 'DIR/models/A.onnx', an external node that only a backend that claims it can run
Float32[7.856131553649902,5.549675464630127]
emb,ids,scale
ids Float32[[22.5,23.0,23.5,24.0,24.5],[0.0,0.5,1.0,1.5,2.0],[10.0,10.5,11.0,11.5,12.0]]
ValueError: Input 'ids' must be Int64, got Int32
ValueError: Input 'ids' must have shape [?], got [1, 1]
RuntimeException
RuntimeException: Cannot read the ONNX model 'DIR/models/missing.onnx'
RuntimeException: Load model from DIR/models/not_a_model.txt failed:Protobuf parsing failed.
ValueError: Unknown provider 'tpu' (this version knows 'cpu' and 'cuda')
