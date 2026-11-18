--TEST--
a graph run again with bindings like the last run's reuses its preparation (Bound::Memo), but not past a change: another shape gives its own result, another dtype or a missing input is refused as on the first run, an extra input is refused every time
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
$g = new Graph(['y' => new Input('a', DType::Float32, ['n']) * 2 + new Input('b', DType::Float32, ['n'])]);
$f = fn(array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [count($v)]);
echo json_encode($g->compute(['a' => $f([1, 2]), 'b' => $f([3, 4])])[0]->toArray()), "\n";
echo json_encode($g->compute(['a' => $f([5, 6]), 'b' => $f([7, 8])])[0]->toArray()), "\n";
echo json_encode($g->compute(['b' => $f([1, 1, 1]), 'a' => $f([1, 2, 3])])[0]->toArray()), "\n";
foreach ([['a' => Buffer::fromString(pack('q*', 1, 2))->view(DType::Int64, [2]), 'b' => $f([3, 4])], ['b' => $f([3, 4])], ['a' => $f([1, 2]), 'b' => $f([3, 4]), 'c' => $f([0])]] as $args) {
    try { $g->compute($args); echo "ran\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
    try { $g->compute(['a' => $f([1, 2]), 'b' => $f([3, 4])]); } catch (Throwable $e) { echo 'the good call: ', $e->getMessage(), "\n"; }
    try { $g->compute($args); echo "ran\n"; } catch (Throwable $e) { echo 'again: ', get_class($e), "\n"; }
}
?>
--EXPECTF--
[5,8]
[17,20]
[3,5,7]
%s: Input 'a' must be Float32, got Int64
again: %s
%s: Missing input 'a'
again: %s
%s: %sc%s
again: %s
