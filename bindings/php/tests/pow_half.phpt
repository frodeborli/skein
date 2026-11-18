--TEST--
pow(x, 0.5) is pow, not sqrt: pow(-inf, 0.5) = +inf and pow(-0, 0.5) = +0 (NumPy's x ** 0.5 gives nan and -0; fuzz seed 911)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Pow, Reciprocal, Sqrt};

foreach ([DType::Float16, DType::Float32, DType::Float64] as $dt) {
    $x = T($dt, [3], [-INF, -0.0, 4.0]);
    echo C(new Pow($x, 0.5)), " ", C(new Reciprocal(new Pow($x, 0.5))), " ", C(new Sqrt($x)), "\n";
}
echo C($x ** 0.5), "\n";
?>
--EXPECT--
Float16["Inf",0.0,2.0] Float16[0.0,"Inf",0.5] Float16["NaN",-0.0,2.0]
Float32["Inf",0.0,2.0] Float32[0.0,"Inf",0.5] Float32["NaN",-0.0,2.0]
Float64["Inf",0.0,2.0] Float64[0.0,"Inf",0.5] Float64["NaN",-0.0,2.0]
Float64["Inf",0.0,2.0]
