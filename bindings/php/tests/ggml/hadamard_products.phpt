--TEST--
ggml: a product with the normalised Sylvester-Walsh-Hadamard matrix (a Float32 constant [n, n], n a power of two: the rotations of Prism ML's Hadamard-folded models) runs as ggml's fast transform and equals the reference backend's product within 1e-5; a matrix that differs from it in one element is an ordinary product (also right; matmul precision 'highest', which the transform meets whatever the precision asked for)
--SKIPIF--
<?php if (!extension_loaded('skein') || !(Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{DType, Tensor};
use Skein\{Graph, Input, MatMul, Project, Reshape};

$devs = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cpu') || str_starts_with($d, 'ggml-cuda')));
foreach ([64, 512] as $n) {
    $s = 1 / sqrt($n);
    $h = [];
    for ($i = 0; $i < $n; $i++) for ($j = 0; $j < $n; $j++) $h[$i][$j] = substr_count(decbin($i & $j), '1') & 1 ? -$s : $s;
    $odd = $h; $odd[3][5] = -$odd[3][5];
    foreach (['hadamard' => $h, 'one element flipped' => $odd] as $what => $m) {
        $H = Tensor::fromArray($m, DType::Float32);
        foreach ([1, 6] as $T) {
            $x = nop_rand([$T, 2 * $n], 3);
            $in = new Input('x', DType::Float32, [$T, 2 * $n]);
            $g = new Graph(['y' => new Reshape(new MatMul(new Reshape($in, [$T, 2, $n]), $H), [$T, 2 * $n])]);   // per block of n features, as CausalLM::rotated()
            $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
            $mx = max(array_map('abs', $want));
            $bad = [];
            foreach ($devs as $dev) {
                $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: 'highest'))->compute($g, ['x' => $x])[0]);
                $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
                if ($d > 1e-5 * $mx) $bad[] = "$dev differs by $d of $mx";
            }
            echo "n=$n $what T=$T: ", $bad ? implode('; ', $bad) : 'within 1e-5 on every device', "\n";
        }
    }
}
?>
--EXPECT--
n=64 hadamard T=1: within 1e-5 on every device
n=64 hadamard T=6: within 1e-5 on every device
n=64 one element flipped T=1: within 1e-5 on every device
n=64 one element flipped T=6: within 1e-5 on every device
n=512 hadamard T=1: within 1e-5 on every device
n=512 hadamard T=6: within 1e-5 on every device
n=512 one element flipped T=1: within 1e-5 on every device
n=512 one element flipped T=6: within 1e-5 on every device
