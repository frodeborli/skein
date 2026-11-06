--TEST--
Claims: a named operation runs whole only on a backend that claims it (the backend gets the step), everywhere else as its decomposition; require_kernels makes a decomposition an error that names the operation, the backend and the reason; the placement says per stage how each ran
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{add, softplus, silu};

$x = new Input('x', DType::Float64, [2]);
$g = new Graph(['y' => add(softplus($x), silu($x))]);
$in = ['x' => T(DType::Float64, [2], [1, 2])];
bgt_set_claims([]);
$g->withBackend('test')->compute($in);
$decomposed = bgt_stats()['nsteps'];
bgt_set_claims(['softplus', 'silu']);
$g->withBackend('test')->compute($in);
$whole = bgt_stats()['nsteps'];
echo "steps: decomposed $decomposed, claimed $whole\n";
bgt_set_claims(['silu']);
$g->withBackend('test')->compute($in);
echo "softplus decomposed, silu whole: ", bgt_stats()['nsteps'], "\n";
// the reference backend claims nothing: the decompositions are the definition
echo json_encode($g->withBackend('reference')->compute($in)[0]->jsonSerialize()), "\n";
// require_kernels: a decomposition is an error
bgt_set_claims(['silu']);
echo E(fn() => $g->withBackend('test', ['require_kernels' => true])->compute($in)), "\n";
bgt_set_claims(['softplus', 'silu']);
$g->withBackend('test', ['require_kernels' => true])->compute($in);
echo "require_kernels with every one claimed: ran\n";
// placement: the stages report how each named operation ran
$p = $g->withBackend('test', ['devices' => ['test:test:0' => '1G']]);
bgt_set_claims(['silu']);
$p->compute($in);
$p->compute($in);
$ran = $p->placement($in)['ran'];
echo count($ran), ' ', $ran[0]['target'], ' ', json_encode($ran[0]['named']), "\n";
?>
--EXPECT--
steps: decomposed 14, claimed 4
softplus decomposed, silu whole: 13
[2.044320266148228,3.8885221669987375]
ValueError: require_kernels: softplus (step 1) would be decomposed on test: the test backend does not list softplus
require_kernels with every one claimed: ran
1 test:test:0 ["softplus: decomposed (the test backend does not list softplus)","silu: kernel"]
