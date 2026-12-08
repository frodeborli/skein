--TEST--
ggml-cuda: numerics 'mixed' (what 'auto' resolves to under prefer 'speed' on a device with integer products of Q8_1 activations): a Q4_K product of a Q8_1 activation with q4k_mma_rows rows (default 3 to 32) is the plugin's own product of the activation's source, other row counts ggml's MMVQ/MMQ bit for bit as under 'llama.cpp' (a plan of one row has no own nodes: one part; a plan of only the own product: no part); within matmul precision 'medium' of the reference's unquantised product; the option q4k_mma_rows sets the rows (none: never; above 8 rows ggml's MMQ quantises the activation's source itself, no own node: ternary round 3, q8k_direct.phpt); deterministic: identical bits run after run (the K slices' sums added in order), also under 'exact'
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 512; $N = 384;
mt_srand(7);
$nb = $N * $K / 256;
$bytes = '';
for ($i = 0; $i < $nb * 144; $i++) $bytes .= chr(mt_rand(0, 255));
for ($b = 0; $b < $nb; $b++) foreach ([0, 2] as $o) $bytes[$b * 144 + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 d and dmin
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$N, $K]);
$wt = new Permute(new Cast($w, DType::Float32), [1, 0]);
$bits = fn($t) => md5(($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString());
foreach ([1, 2, 3, 8, 32] as $T) {
    $in = new Input('x', DType::Float32, [$T, $K]);
    $x = nop_rand([$T, $K], 2);
    $g = new Graph(['y' => new MatMul(new Cast(new Cast($in, 'q8_1'), DType::Float32), $wt)]);   // llama.cpp's numerics: the activation quantised to Q8_1
    $plain = nop_flat((new Project(backend: 'reference'))->compute((new Graph(['y' => new MatMul($in, $wt)])), ['x' => $x])[0]);
    $run = function (string $num, array $opt = [], bool $det = false) use ($g, $x) {
        $gp = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $opt, numerics: $num, deterministic: $det);
        $o = $gp->compute($g, ['x' => $x])[0];
        return [$o, $gp->stats($g)['plans'][0]['backend_info']];
    };
    [$l, $li] = $run('llama.cpp');
    [$m, $mi] = $run('mixed');
    [$n, $ni] = $run('mixed', ['q4k_mma_rows' => 'none']);
    $own = $mi['own_nodes'] > 0;
    $err = 0; $mv = nop_flat($m); $sc = max(array_map('abs', $plain));
    foreach ($plain as $i => $v) $err = max($err, abs($v - $mv[$i]) / $sc);
    printf("T=%d: mixed %s, %s llama.cpp's; parts %d%s; q4k_mma_rows=none: %s\n", $T, $own ? 'own product' : 'ggml', $bits($m) === $bits($l) ? 'bits of' : 'not', $mi['parts'],
        $own ? '; within \'medium\' of the unquantised product: ' . ($err < matmul_bound('medium') ? 'yes' : "no ($err)") : '', $ni['own_nodes'] === 0 && $bits($n) === $bits($l) ? "llama.cpp's" : 'own');
    if ($T === 8) {
        foreach (['mixed', 'exact'] as $num) {
            $seen = [];
            for ($i = 0; $i < 6; $i++) { [$d, $di] = $run($num, [], true); $seen[$bits($d)] = 1; }
            echo "  deterministic $num: ", count($seen) === 1 ? 'identical bits' : count($seen) . ' different results', ($di['own_nodes'] ? ', own product' : ', not own'), "\n";
        }
        [, $wi] = $run('mixed', ['q4k_mma_rows' => '9:16']);
        echo "  q4k_mma_rows=9:16: ", $wi['own_nodes'] ? 'own product' : 'ggml', "\n";
    }
}
?>
--EXPECT--
T=1: mixed ggml, bits of llama.cpp's; parts 1; q4k_mma_rows=none: llama.cpp's
T=2: mixed ggml, bits of llama.cpp's; parts 1; q4k_mma_rows=none: llama.cpp's
T=3: mixed own product, not llama.cpp's; parts 0; within 'medium' of the unquantised product: yes; q4k_mma_rows=none: llama.cpp's
T=8: mixed own product, not llama.cpp's; parts 0; within 'medium' of the unquantised product: yes; q4k_mma_rows=none: llama.cpp's
  deterministic mixed: identical bits, own product
  deterministic exact: identical bits, own product
  q4k_mma_rows=9:16: ggml
T=32: mixed own product, not llama.cpp's; parts 0; within 'medium' of the unquantised product: yes; q4k_mma_rows=none: llama.cpp's
