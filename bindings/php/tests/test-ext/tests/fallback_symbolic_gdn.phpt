--TEST--
(ternary round 2) A run handed back (SK_E_UNSUPPORTED) of a program whose sizes are symbolic runs on the reference backend decomposed for the run's shapes: gated_delta_rule's decomposition needs its number of tokens, and the fallback failed with "the number of tokens of gated_delta_rule() must be known when the graph is built" (ggml 1.0: a Qwen3.5 decode split over ggml-cuda, ggml-vulkan and ggml-cpu, ggml-vulkan refusing its Float32 products). One token and several, twice each (the decomposition per shape, kept)
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../named_ops.inc';
use Buffers\DType;
use Skein\{Exp, GatedDeltaRule, Graph, Input, Neg, Project, Sigmoid};

[$dk, $hk, $hv] = [8, 2, 4];
$I = ['q' => new Input('q', DType::Float32, [1, 'T', $hk, $dk]), 'k' => new Input('k', DType::Float32, [1, 'T', $hk, $dk]), 'v' => new Input('v', DType::Float32, [1, 'T', $hv, $dk]),
    'g' => new Input('g', DType::Float32, [1, 'T', $hv]), 'b' => new Input('b', DType::Float32, [1, 'T', $hv]), 's' => new Input('s', DType::Float32, [1, $hv, $dk, $dk])];
[$o, $sn] = array_values((new GatedDeltaRule($I['q'], $I['k'], $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), $I['s']))->results);
$g = new Graph(['o' => $o, 's' => $sn]);
mt_srand(5);
bgt_set_claims(['gated_delta_rule']);
bgt_set_run_unsupported(true);
foreach ([1, 5, 1, 5] as $t) {
    $in = ['q' => nop_rand([1, $t, $hk, $dk]), 'k' => nop_rand([1, $t, $hk, $dk]), 'v' => nop_rand([1, $t, $hv, $dk]), 'g' => nop_rand([1, $t, $hv], 0.5), 'b' => nop_rand([1, $t, $hv], 0.5),
        's' => nop_rand([1, $hv, $dk, $dk], 0.3)];
    $want = array_map(fn($x) => nop_flat($x), (new Project(backend: 'reference'))->compute($g, $in));
    try {
        $got = array_map(fn($x) => nop_flat($x), (new Project(backend: 'test'))->compute($g, $in));
        echo "T=$t: ", $got === $want ? "as the reference backend" : "DIFFERS", "\n";
    } catch (Throwable $e) { echo "T=$t: ", $e->getMessage(), "\n"; }
}
bgt_set_run_unsupported(false);
?>
--EXPECT--
T=1: as the reference backend
T=5: as the reference backend
T=1: as the reference backend
T=5: as the reference backend
