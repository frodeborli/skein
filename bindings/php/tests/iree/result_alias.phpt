--TEST--
iree on the CPU: a result that IREE returns in the caller's memory (a reshape of an input used in place) is a copy of its own: freeing the input leaves it intact
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/skein-iree-phpt-alias
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\reshape;

$x = new Input('x', DType::Float32, [2, 4]);
$g = (new Graph(['y' => reshape($x, [8])]))->withBackend('iree');
$in = f32(range(1, 8), [2, 4]);
$r = $g->compute(['x' => $in])[0];
unset($in);
$junk = []; for ($i = 0; $i < 64; $i++) $junk[] = Buffer::fromString(str_repeat("\xff", 32));
echo json_encode(vals($r)), "\n";
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/skein-iree-phpt-alias/*')); @rmdir('/tmp/skein-iree-phpt-alias'); ?>
--EXPECT--
[1,2,3,4,5,6,7,8]
