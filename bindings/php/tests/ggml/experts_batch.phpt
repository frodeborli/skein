--TEST--
ggml: a mixture-of-experts block in the batch form ([batch, seq, hidden], several rows of tokens): the router (softmax -> topk -> normalised, several rows of any rank) and the expert products equal the reference on every device (within the products of matmul precision medium; 8 rows of products: ggml-metal declines more in Float32 at 'medium'); the block batches (broadcast_to may read the batch size at the axis its value already carries the batch on)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use function Skein\{softmax, topk, reshape, take, broadcast_to, matmul, sum, permute_dims};

$x = new Input('x', DType::Float32, ['batch', 'seq', 8]);
[$b, $t] = [$x->shape[0], $x->shape[1]];
$W = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i), range(0, 31))))->view(DType::Float32, [8, 4]);
$E = Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i), range(0, 4 * 6 * 8 - 1))))->view(DType::Float32, [4, 6, 8]);
$probs = softmax(reshape(matmul($x, $W), [$b, $t, 4]), -1);
[$w, $idx] = topk($probs, 2, -1);
$w = $w / sum($w, -1, true);
$idx = reshape($idx, [$b, -1]);                                                                         // [B, T * k]
$xb = reshape(broadcast_to(reshape($x, [$b, $t, 1, 8]), [$b, $t, 2, 8]), [$b, -1, 1, 8]);              // [B, T * k, 1, hid]
$mm = matmul($xb, permute_dims(take($E, $idx, 0), [0, 1, 3, 2]));                                       // [B, T * k, 1, out]
$y = sum(reshape($mm, [$b, $t, 2, 6]) * reshape($w, [$b, $t, 2, 1]), 2);                                // [B, T, out]

$xv = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.3), range(0, 2 * 2 * 8 - 1))))->view(DType::Float32, [2, 2, 8]);
$want = (new Project(backend: 'reference'))->compute((new Graph(['y' => $y])), ['x' => $xv])[0]->jsonSerialize();
foreach (Skein\backends()['ggml'] as $d) {
    $g = new Graph(['y' => $y]);
    $pd = new Project(backend: 'ggml', options: ['device' => $d]);
    $got = $pd->compute($g, ['x' => $xv])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    $e = 0;
    foreach ($want as $i => $rows) foreach ($rows as $j => $r) foreach ($r as $k => $v) $e = max($e, abs($v - $got[$i][$j][$k]));
    echo $d === Skein\backends()['ggml'][0] ? 'batches: ' . json_encode($pd->stats($g)['batching']['enabled']) . "\n" : '';
    if ($e > 1e-3) echo "$d: max err $e\n";
}
echo "done\n";
?>
--EXPECT--
batches: true
done
