<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * php attention.php <device, e.g. ggml-cuda:0 | ggml-vulkan:0> <queries:keys,queries:keys,...>: the attention microbenchmark. The plan times the attention as the backend
 * (ggml) runs it against the standard library's flashAttention and, for one query, flashDecoding, each a small program on the device (16 heads over 8 of
 * dimension 128, Float32, causal for more than one query); SKEIN_TIMING=1 prints the three times (us) on stderr, which suite.php parses. The caller sets
 * SKEIN_KERNEL_NOCACHE=1 so that the measurement runs in every process.
 */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Attention};
[, $dev, $pairs] = $argv;
foreach (explode(',', $pairs) as $pair) {
[$t, $s] = array_map('intval', explode(':', $pair)); [$hq, $hk, $d] = [16, 8, 128];
$g = new Graph(['o' => new Attention(new Input('q', DType::Float32, [1, $hq, $t, $d]), new Input('k', DType::Float32, [1, $hk, $s, $d]), new Input('v', DType::Float32, [1, $hk, $s, $d]), causal: $t > 1)]);
$T = fn(int $n, array $sh) => Buffer::fromString(str_repeat(pack('g', 0.01), $n))->view(DType::Float32, $sh);
(new Project(backend: 'ggml', options: ['device' => $dev]))->compute($g, ['q' => $T($hq * $t * $d, [1, $hq, $t, $d]), 'k' => $T($hk * $s * $d, [1, $hk, $s, $d]), 'v' => $T($hk * $s * $d, [1, $hk, $s, $d])]);
}
