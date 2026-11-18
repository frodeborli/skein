--TEST--
Claims: a named operation runs whole only on a backend that claims it (the backend gets the step), everywhere else as its decomposition; require_kernels makes a decomposition an error that names the operation, the backend and the reason; the placement says per stage how each ran
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\{Add, Silu, Softplus};

$x = new Input('x', DType::Float64, [2]);
$g = new Graph(['y' => new Add(new Softplus($x), new Silu($x))]);
$in = ['x' => T(DType::Float64, [2], [1, 2])];
bgt_set_claims([]);
(new Skein\Project(backend: 'test'))->compute($g, $in);
$decomposed = bgt_stats()['nsteps'];
bgt_set_claims(['softplus', 'silu']);
(new Skein\Project(backend: 'test'))->compute($g, $in);
$whole = bgt_stats()['nsteps'];
echo "steps: decomposed $decomposed, claimed $whole\n";
bgt_set_claims(['silu']);
(new Skein\Project(backend: 'test'))->compute($g, $in);
echo "softplus decomposed, silu whole: ", bgt_stats()['nsteps'], "\n";
// the reference backend claims nothing: the decompositions are the definition
echo json_encode((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]->jsonSerialize()), "\n";
// require_kernels: a decomposition is an error
bgt_set_claims(['silu']);
echo E(fn() => (new Skein\Project(backend: 'test', options: ['require_kernels' => true]))->compute($g, $in)), "\n";
bgt_set_claims(['softplus', 'silu']);
(new Skein\Project(backend: 'test', options: ['require_kernels' => true]))->compute($g, $in);
echo "require_kernels with every one claimed: ran\n";
// placement: the stages report how each named operation ran
$p = new Skein\Project(backend: 'test', options: ['devices' => ['test:test:0' => '1G']]);
bgt_set_claims(['silu']);
$p->compute($g, $in);
$p->compute($g, $in);
$ran = $p->placement($g, $in)['ran'];
echo count($ran), ' ', $ran[0]['target'], ' ', json_encode($ran[0]['named']), "\n";
?>
--EXPECT--
steps: decomposed 14, claimed 4
softplus decomposed, silu whole: 13
[2.044320266148228,3.8885221669987375]
ValueError: require_kernels: softplus (step 1) would be decomposed on test: the test backend does not list softplus
require_kernels with every one claimed: ran
1 test:test:0 ["softplus: decomposed (the test backend does not list softplus)","silu: kernel"]
