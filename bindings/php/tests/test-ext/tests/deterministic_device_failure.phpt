--TEST--
Round 99: a deterministic placed recipe whose stage fails at run time (the test backend's test-gpu:0, skein_test.failing_device) is an error and is not placed again without it; with replan: true a warning, the placement without it, and the result; not deterministic: placed again as before
--SKIPIF--
<?php if (!extension_loaded('skein_test') || !isset(Skein\backends()['test'])) die('skip needs the skein_test backend'); ?>
--INI--
skein_test.failing_device=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
$n = 512;   // (a product large enough that the placement puts it on the GPU, by the default speeds)
$w = T(DType::Float64, [$n, $n], array_map(fn($k) => ($k % 7) / 7, range(0, $n * $n - 1)));
$g = new Skein\Graph(['y' => new Skein\Sum(new Skein\MatMul(new Skein\Input('x', DType::Float64, [3, $n]), $w), axis: 1)]);
$in = ['x' => T(DType::Float64, [3, $n], array_fill(0, 3 * $n, 0.5))];
set_error_handler(function ($no, $msg) { echo 'warning: ', preg_replace('/^Skein\\\\Project::compute\(\): /', '', $msg), "\n"; return true; });
foreach ([['deterministic', true, false], ['deterministic, replan', true, true], ['not deterministic', false, null]] as [$what, $det, $replan]) {
    $p = new Skein\Project('test:test-gpu:0, reference:cpu', deterministic: $det, replan: $replan);
    echo "$what: ";
    echo $p->placement($g, $in)['stages'][0]['target'], ' first; ';
    try { echo json_encode($p->compute($g, $in)[0]->jsonSerialize()), "\n"; }
    catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
?>
--EXPECT--
deterministic: test:test-gpu:0 first; RuntimeException: deterministic: a stage on test:test-gpu:0 failed (the test device test-gpu:0 failed (skein_test.failing_device)); the plan is not placed again without it (the policy key replan allows that, with a warning)
deterministic, replan: test:test-gpu:0 first; warning: A stage of the placement failed on test:test-gpu:0 (the test device test-gpu:0 failed (skein_test.failing_device)); the model is placed again without it
[56173.50000000001,56173.50000000001,56173.50000000001]
not deterministic: test:test-gpu:0 first; warning: A stage of the placement failed on test:test-gpu:0 (the test device test-gpu:0 failed (skein_test.failing_device)); the model is placed again without it
[56173.50000000001,56173.50000000001,56173.50000000001]
