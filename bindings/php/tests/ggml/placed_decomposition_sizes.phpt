--TEST--
placement: a stage of a program placed per shape that needs a decomposition is decomposed at its inputs' sizes. fd90156 gave the specialised
program the base's expressions so that a stage could decompose, but decompose_stage rebuilt the stage from those expressions, whose sizes are
symbolic: a reshape to the input's length and an arange of it had unknown dimensions, which ggml refused ("an unknown dimension"), and with no other
target the run failed (gpt-oss-20b over ggml-cuda capped at 6G and ggml-cpu:0, whose stages decompose for the exact numerics: "No target of the
placement can run the operation 'dim'"). Now each round of the decomposition is specialised as the stage was: its inputs' sizes, and the shape
values earlier stages compute (the length a reshape reads). Here topk (no ggml kernel) next to such a reshape and arange, over ggml-cpu:0 and
reference:cpu capped at 1 KB
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Topk, Reshape, Arange, Cast};
$x = new Input('x', DType::Float32, [1, 'T', 64]);
$W = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, 64 * 64 - 1))))->view(DType::Float32, [64, 64]);
$t = $x->shape[1];
$h = new Reshape(new MatMul(new Reshape($x, [$t, 64]), $W), [1, $t, 64]);          // sizes from the input's length
$pos = new Reshape(new Cast(new Arange(0, $t), DType::Float32), [1, $t, 1]);       // an arange of it
$g = new Graph(['v' => (new Topk($h + $pos, 2))->values]);
foreach ([5, 9] as $n) {
    $xv = Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i * 0.11), range(0, $n * 64 - 1))))->view(DType::Float32, [1, $n, 64]);
    [$want] = array_values((new Project(backend: 'reference'))->compute($g, ['x' => $xv]));
    try {
        $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0', 'reference:cpu' => '1K']]);
        [$y] = array_values(@$p->compute($g, ['x' => $xv]));
        $d = 0; foreach ($y->toArray()[0] as $r => $row) foreach ($row as $c => $v) $d = max($d, abs($v - $want->toArray()[0][$r][$c]));
        echo "T=$n: ", implode(' > ', array_map(fn($s) => $s['target'], $p->placement($g, ['x' => $xv])['stages'])), '; ', $d < 1e-4 ? 'as the reference' : "differs by $d", "\n";
    } catch (Throwable $e) { echo "T=$n: ", get_class($e), ': ', $e->getMessage(), "\n"; }
}
?>
--EXPECT--
T=5: ggml:ggml-cpu:0; as the reference
T=9: ggml:ggml-cpu:0; as the reference
