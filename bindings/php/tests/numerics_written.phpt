--TEST--
The setting 'numerics' (cleanup round 1): libskein writes the activation quantisations, one owner: under 'llama.cpp' a product whose weight is block-quantised (Q8_0, Q5_0: any block format, through its cast and transpose) reads its activation quantised to Q8_1, bit for bit as the same graph with the quantisation written by hand; 'exact', unset (as written) and 'auto' on the reference backend (no integer products: exact) leave it as it is; a Float32 weight's product is never quantised; and a setting changed after a run applies to the next run. Before, skein-std's CausalLM::act() and SkeinLang's interpreter each wrote them (SkeinLang only for Q8_0, Q4_K, Q5_K, Q6_K: not Q5_0), and a graph that did not write them was exact under every numerics
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Cast, MatMul, Mul, Permute, Quantized};

// a block of 32 whose first value is 100 and the others 0.3: quantised to Q8_1 (d = 100/127) the others round to 0; the weight of the first column is 0
$K = 256;
$xv = [];
for ($i = 0; $i < 2 * $K; $i++) $xv[] = $i % 32 === 0 ? 100.0 : 0.3;
$x = Buffer::fromString(pack('g*', ...$xv))->view(DType::Float32, [2, $K]);
$wv = [];
for ($n = 0; $n < 4; $n++) for ($k = 0; $k < $K; $k++) $wv[] = $k % 32 === 0 ? 0.0 : 1.0;
$wf = Buffer::fromString(pack('g*', ...$wv))->view(DType::Float32, [4, $K]);
$in = new Input('x', DType::Float32, [2, $K]);
$a = new Mul($in, 1.0);
$v = fn(Graph $g, Skein\Project $p) => round(unpack('g', $p->compute($g, ['x' => $x])[0]->buffer->toString())[1], 4);
foreach (['q8_0', 'q5_0'] as $f) {
    $wq = new Permute(new Cast(new Quantized(Skein\quantize_blocks($wf, $f), $f, [4, $K]), DType::Float32), [1, 0]);
    $byHand = new Graph(['y' => new MatMul(new Cast(new Cast($a, 'q8_1'), DType::Float32), $wq)]);
    $g = new Graph(['y' => new MatMul($a, $wq)]);
    $want = $v($byHand, new Skein\Project(backend: 'reference', numerics: 'llama.cpp'));
    $exact = $v($g, new Skein\Project(backend: 'reference', numerics: 'exact'));
    echo "$f: llama.cpp ", $v($g, new Skein\Project(backend: 'reference', numerics: 'llama.cpp')) === $want ? 'as written by hand' : 'differs', ", by hand $want against exact $exact\n";
    echo "$f: unset ", $v($g, new Skein\Project(backend: 'reference')) === $exact ? 'exact' : 'quantised', ", auto on the reference ", $v($g, new Skein\Project(backend: 'reference', numerics: 'auto')) === $exact ? 'exact' : 'quantised', "\n";
    $p = new Skein\Project(backend: 'reference');
    $p->add($g, numerics: 'exact');
    $first = $v($g, $p);
    $p->add($g, numerics: 'llama.cpp');
    echo "$f: changed from exact to llama.cpp after a run: ", $first === $exact && $v($g, $p) === $want ? 'the next run quantised' : 'not applied', "\n";
}
$dense = new Graph(['y' => new MatMul($a, new Permute($wf, [1, 0]))]);
echo "a Float32 weight under llama.cpp: ", $v($dense, new Skein\Project(backend: 'reference', numerics: 'llama.cpp')) === $v($dense, new Skein\Project(backend: 'reference', numerics: 'exact')) ? 'as it is' : 'quantised', "\n";
?>
--EXPECTF--
q8_0: llama.cpp as written by hand, by hand %f against exact %f
q8_0: unset exact, auto on the reference exact
q8_0: changed from exact to llama.cpp after a run: the next run quantised
q5_0: llama.cpp as written by hand, by hand %f against exact %f
q5_0: unset exact, auto on the reference exact
q5_0: changed from exact to llama.cpp after a run: the next run quantised
a Float32 weight under llama.cpp: as it is
