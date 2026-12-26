--TEST--
ggml (cleanup): a step no target can run because its value is past the device's limit (sk_backend_device.max_value_elements: 2^31 - 1 elements on ggml) is a plan that does not fit (DoesNotFitException, breakdown 'too_large'), not a graph nobody runs (issue #27); the exceptions carry libskein's status as their code (Skein\E_UNSUPPORTED, Skein\E_OUT_OF_MEMORY)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{BroadcastTo, Graph, Input, Project, Sum};

$a = new Input('a', DType::Float32, [2, 1024]);
$in = ['a' => Buffer::fromString(str_repeat(pack('f', 1.0), 2048))->view(DType::Float32, [2, 1024])];
foreach ([1048577, 1000] as $n) {
    $g = new Graph(['y' => new Sum(new BroadcastTo($a, [$n, 2, 1024]) * 2.0, 0)]);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $p->add($g);
    try {
        $p->placement($g, $in);
        echo $n, ": placed\n";
    } catch (Skein\DoesNotFitException $e) {
        echo $n, ': does not fit, too_large ', var_export($e->breakdown['too_large'] ?? false, true), ', code ', $e->getCode() > 0 ? 'set' : 'zero', "\n";
    } catch (Throwable $e) {
        echo $n, ': ', get_class($e), ': ', substr($e->getMessage(), 0, 150), "\n";
    }
}
echo 'constants: ', Skein\E_UNSUPPORTED > 0 && Skein\E_OUT_OF_MEMORY > 0 && Skein\E_UNSUPPORTED !== Skein\E_OUT_OF_MEMORY ? 'distinct' : 'wrong', "\n";
?>
--EXPECT--
1048577: does not fit, too_large true, code set
1000: placed
constants: distinct
