--TEST--
plans (widen round 13): a graph compiled again after a SKEIN_ setting of the environment changed (putenv(), as a test turns a backend's switch on) gets a plan of the new setting. The plan cache shared plans by the program's structure and options alone, so the second compile was given the first plan: a switch turned on in the process changed nothing (tests/ggml/erf_own_adamw_shared.phpt measured the same plan twice). The SKEIN_ variables are part of the plan's key now
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0 (the switch: the own erf kernel)'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Erf, Graph, Input, Project};
$g = new Graph(['y' => new Erf(new Input('x', DType::Float32, [64]))]);
$in = ['x' => Buffer::fromString(pack('g*', ...range(0, 63)))->view(DType::Float32, [64])];
$nodes = [];
foreach ([false, true, false] as $off) {
    putenv($off ? 'SKEIN_GGML_NO_OWN_ERF=1' : 'SKEIN_GGML_NO_OWN_ERF');
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $p->compute($g, $in);
    $nodes[] = $p->plan($g)['plans'][0]['info']['nodes'];
}
putenv('SKEIN_GGML_NO_OWN_ERF');
echo "the own kernel: one node: ", var_export($nodes[0] === 1, true), "; SKEIN_GGML_NO_OWN_ERF=1: the polynomial: ", var_export($nodes[1] > 5, true), "; unset again: one node: ", var_export($nodes[2] === 1, true), "\n";
?>
--EXPECT--
the own kernel: one node: true; SKEIN_GGML_NO_OWN_ERF=1: the polynomial: true; unset again: one node: true
