--TEST--
placement: (archs round 9) a stage whose device has no memory for it after every attempt of the placement is a refusal, Skein\DoesNotFitException
with the backend's message, not a RuntimeException. gpt-oss-120b's second step graph over the 3090 and ggml-cpu:0 ended in "RuntimeException: ggml:
no memory on ggml-cuda:0 for the weights" (the ggml plugin's test hook pass_delay_us=-2: every compile on the device is out of memory)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType};
use Skein\{Graph, Input, Project, MatMul};
$w = Tensor::fromArray([[1, 0], [0, 1], [1, 1]], DType::Float32);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, 3]), $w)]);
$x = Tensor::fromArray([[1, 2, 3]], DType::Float32);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0'], 'stage_options' => ['ggml' => ['pass_delay_us' => 'ggml-cpu:0=-2']]]);
try {
    $p->compute($g, ['x' => $x]);
    echo "ran\n";
} catch (Throwable $e) {
    echo get_class($e), ': ', str_contains($e->getMessage(), 'does not fit') ? 'does not fit' : 'other', '; ', str_contains($e->getMessage(), 'pass_delay_us=-2') ? "the backend's message" : $e->getMessage(), "\n";
}
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);   // (the same graph without the hook runs)
echo json_encode(array_values($p->compute($g, ['x' => $x]))[0]->toArray()), "\n";
?>
--EXPECT--
Skein\DoesNotFitException: does not fit; the backend's message
[[4,5]]
