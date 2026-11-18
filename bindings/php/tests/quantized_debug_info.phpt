--TEST--
var_dump() and print_r() of a block-quantised tensor's Expression name its block format (regression: they read the Buffers dtype of a format Buffers does not have and crashed)
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Skein\{Cast, Quantized};
require __DIR__ . '/helpers.inc';
$q = new Quantized(T(Buffers\DType::UInt8, [40]), 'q4_1', [2, 32]);
print_r($q);
var_dump(new Cast($q, Buffers\DType::Float32));
?>
--EXPECTF--
Skein\Quantized Object
(
    [op] => tensor
    [dtype] => q4_1
    [shape] => Array
        (
            [0] => 2
            [1] => 32
        )

)
object(Skein\Cast)#%d (4) {
  ["op"]=>
  string(4) "cast"
  ["dtype"]=>
  string(7) "float32"
  ["shape"]=>
  array(2) {
    [0]=>
    int(2)
    [1]=>
    int(32)
  }
  ["operands"]=>
  array(1) {
    [0]=>
    string(6) "Tensor"
  }
}
