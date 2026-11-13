--TEST--
import of a real model: SmolLM2-135M-Instruct's ONNX export (Float16; its com.microsoft nodes decompose into the named operations rms_norm, rope_tables and attention) on the reference backend gives onnxruntime's logits and caches (CPU) for a prompt of 6 tokens and one decoding step with the cache (SKEIN_TEST_SMOLLM2_ONNX: the model file)
--SKIPIF--
<?php
if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)');
if (str_contains((string)getenv('LD_PRELOAD'), 'libasan')) die('skip a 135M-parameter model is too slow under AddressSanitizer');
if (!is_file(getenv('SKEIN_TEST_SMOLLM2_ONNX') ?: '/home-lvm/frode/skein/models-smol/fp16/model.onnx')) die('skip no SmolLM2 ONNX model (set SKEIN_TEST_SMOLLM2_ONNX)');
?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;

$g = Skein\onnx\load(getenv('SKEIN_TEST_SMOLLM2_ONNX') ?: '/home-lvm/frode/skein/models-smol/fp16/model.onnx');
$ext = [];
$seen = new SplObjectStorage;
$st = array_values($g->outputs);
while ($st) {
    $e = array_pop($st);
    if (!$e instanceof Skein\Expression || isset($seen[$e])) continue;
    $seen[$e] = true;
    if ($e->op->value === 'external') $ext[$e->attributes['onnx_op'] ?? $e->name] = true;
    foreach ($e->inputs as $i) $st[] = $i;
}
ksort($ext);
echo 'external nodes (onnxruntime runs them whole, other backends their decompositions): ', implode(', ', array_keys($ext)), "\n";

function feeds(array $ids, int $pos0, ?array $past): array
{
    $n = count($ids);
    $in = ['input_ids' => T(DType::Int64, [1, $n], $ids), 'position_ids' => T(DType::Int64, [1, $n], range($pos0, $pos0 + $n - 1)),
           'attention_mask' => T(DType::Int64, [1, $pos0 + $n], array_fill(0, $pos0 + $n, 1))];
    for ($l = 0; $l < 30; $l++) foreach (['key', 'value'] as $kv) $in["past_key_values.$l.$kv"] = $past ? $past["present.$l.$kv"] : T(DType::Float16, [1, 3, 0, 64]);
    return $in;
}
function f32(Buffers\Tensor $t): array
{
    $o = [];
    $j = (new Skein\Graph(['y' => Skein\cast($t, DType::Float32)]))->compute([])[0]->jsonSerialize();
    array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; });
    return $o;
}
$names = array_keys($g->outputs);
$ids = [1, 504, 3458, 314, 260, 1789];
$res = [];
foreach (['onnxruntime', 'reference'] as $b) {
    $gb = $g->withBackend($b);
    $o1 = array_combine($names, $gb->compute(feeds($ids, 0, null)));
    $o2 = array_combine($names, $gb->compute(feeds([2000], count($ids), $o1)));
    $res[$b] = ['prompt logits' => f32($o1['logits']), 'decoding logits' => f32($o2['logits']), 'last layer key cache' => f32($o2['present.29.key'])];
}
foreach ($res['reference'] as $what => $a) {
    $c = $res['onnxruntime'][$what];
    $d = $mx = 0.0;
    foreach ($a as $i => $v) { $d = max($d, abs($v - $c[$i])); $mx = max($mx, abs($c[$i])); }
    /* Float16 results: the two backends round differently along the way (onnxruntime's fused kernels); a few units in the last place of the largest value */
    echo $what, ': ', count($a), ' values, ', $d <= 4e-3 * $mx ? 'within 4e-3 of the largest' : "differ by $d (largest $mx)", "\n";
}
$am = fn(array $v, int $from) => array_search(max(array_slice($v, $from)), array_slice($v, $from));
echo 'the same next token: ', $am($res['reference']['prompt logits'], 5 * 49152) === $am($res['onnxruntime']['prompt logits'], 5 * 49152) && $am($res['reference']['decoding logits'], 0) === $am($res['onnxruntime']['decoding logits'], 0) ? 'yes' : 'no', "\n";
?>
--EXPECT--
external nodes (onnxruntime runs them whole, other backends their decompositions): GroupQueryAttention, RotaryEmbedding, SimplifiedLayerNormalization, SkipSimplifiedLayerNormalization
prompt logits: 294912 values, within 4e-3 of the largest
decoding logits: 49152 values, within 4e-3 of the largest
last layer key cache: 1344 values, within 4e-3 of the largest
the same next token: yes
