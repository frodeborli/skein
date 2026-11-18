--TEST--
A run the backend hands back (SK_E_UNSUPPORTED) runs on the reference backend with every named operation decomposed, also those the backend claimed: the reference backend never receives an operation it cannot run
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\{RmsNorm, Silu, Softplus};

$x = new Input('x', DType::Float64, [2, 4]);
$w = T(DType::Float64, [4], [1, 2, 3, 4]);
$g = new Graph(['y' => new Silu(new RmsNorm($x, $w, 1e-6) + new Softplus($x))]);
$in = ['x' => T(DType::Float64, [2, 4], [1, -2, 3, -4, 0.5, 0.25, -1, 2])];
$want = json_encode((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]->jsonSerialize());
bgt_set_claims(['rms_norm', 'silu']);
bgt_set_run_unsupported(true);
$got = json_encode((new Skein\Project(backend: 'test'))->compute($g, $in)[0]->jsonSerialize());
echo $got === $want ? "as the reference\n" : "$got\n$want\n";
// through a placement: a stage with a named operation is not run on the host stage-wise; the run as a whole is handed back and runs as above
$got = json_encode((new Skein\Project(backend: 'test', options: ['devices' => ['test:test:0' => '1G']]))->compute($g, $in)[0]->jsonSerialize());
echo $got === $want ? "placed: as the reference\n" : "$got\n$want\n";
bgt_set_run_unsupported(false);
?>
--EXPECT--
as the reference
placed: as the reference
