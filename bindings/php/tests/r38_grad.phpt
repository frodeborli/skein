--TEST--
grad(): defects the differential op tests (tools/diffops) found in round 38: the derivatives of a binary operation whose operands have another dtype than its result are computed in the result's (pow(Float32, Float16) took b - 1 in Float16: 3e-4 off); topk()'s gradient along any axis of any rank (was refused other than along the last axis of at most 2 dimensions)
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\{Arange, Cast, Mul, Pow, Reshape, Sum};

$a = Buffer::fromString(pack('g*', 0.7, 1.9, 2.6, 0.3, 1.1, 3.2))->view(DType::Float32, [2, 3]);
$b = (new Cast(Buffer::fromString(pack('g*', 0.0123, -1.37, 0.51))->view(DType::Float32, [3]), DType::Float16))->compute();
$A = new Input('a', DType::Float32, [2, 3]);
$B = new Input('b', DType::Float16, [3]);
[$ga] = Skein\grad(new Sum(new Pow($A, $B)), [$A]);
$got = $ga->compute(['a' => $a, 'b' => $b]);
$bad = 0;
for ($r = 0; $r < 2; $r++) for ($c = 0; $c < 3; $c++) {
    $x = $a[$r][$c]; $e = $b[$c];
    $want = $e * $x ** ($e - 1);   /* (in double, with the exponent's Float16 value) */
    if (abs($got[$r][$c] - $want) > 4e-7 * abs($want)) { $bad++; printf("d/da[%d][%d] = %.9g, want %.9g\n", $r, $c, $got[$r][$c], $want); }
}
echo $bad ? "pow: $bad off\n" : "pow: the derivatives in Float32\n";

/* topk's gradient: the seed's values at the positions of the k values, zero elsewhere, along any axis */
$v = []; for ($i = 0; $i < 2 * 3 * 4; $i++) $v[] = (($i * 7) % 24) * 0.5 - 3;
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [2, 3, 4]);
$X = new Input('x', DType::Float32, [2, 3, 4]);
foreach ([[0, true], [1, false], [2, true], [-2, true]] as [$ax, $largest]) {
    $axn = $ax < 0 ? $ax + 3 : $ax;
    $kd = [2, 3, 4]; $kd[$axn] = 2;
    [$vals, $idx] = (fn($t) => [$t, $t->indices])(new Skein\Topk($X, 2, $ax, $largest));
    [$g] = Skein\grad(new Sum(new Mul($vals, new Reshape(new Arange(1.0, 1.0 + array_product($kd), 1.0, DType::Float32), $kd))), [$X]);
    [$gv, $iv] = [$g->compute(['x' => $x]), $idx->compute(['x' => $x])];
    $want = array_fill(0, 24, 0.0);
    for ($i = 0; $i < $kd[0]; $i++) for ($j = 0; $j < $kd[1]; $j++) for ($k = 0; $k < $kd[2]; $k++) {
        $pos = [$i, $j, $k]; $pos[$axn] = $iv[$i][$j][$k];
        $want[($pos[0] * 3 + $pos[1]) * 4 + $pos[2]] += 1 + ($i * $kd[1] + $j) * $kd[2] + $k;
    }
    $gf = array_values(unpack('g*', $gv->buffer->toString()));
    printf("topk axis %d %s: %s\n", $ax, $largest ? 'largest' : 'smallest', $gf == $want ? 'the seed at the k positions' : 'differs ' . json_encode($gf));
}
?>
--EXPECT--
pow: the derivatives in Float32
topk axis 0 largest: the seed at the k positions
topk axis 1 smallest: the seed at the k positions
topk axis 2 largest: the seed at the k positions
topk axis -2 largest: the seed at the k positions
