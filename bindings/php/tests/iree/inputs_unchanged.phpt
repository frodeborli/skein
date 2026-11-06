--TEST--
iree: a module does not write into the caller's input (IREE updates an imported buffer in place when it is the base of an update_slice: the plugin gives the module a copy), except where the input is also the destination of the result (computeInto over the input: a KV cache updated where it is); host and device inputs, every target
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\update_slice;

$targets = ['cpu' => null];
foreach (Skein\iree\devices() as $d) if ($d['kind'] !== 'cpu' && !str_contains($d['label'], 'llvmpipe') && !getenv('SKEIN_IREE_NO_GPU')) $targets[$d['kind']] ??= $d['name'];
$ok = true;
$g0 = new Graph(['y' => update_slice(new Input('x', DType::Float32, [8]), new Input('v', DType::Float32, [2]), [3])]);
foreach ($targets as $kind => $name) {
    $g = $g0->withBackend('iree', $name ? ['target' => $name] : []);
    $dev = $name ? new Skein\iree\Device($name) : null;
    $x = f32(range(1, 8), [8]);
    $v = f32([100, 200], [2]);
    if ($dev) { $x = $x->to($dev); $v = $v->to($dev); }
    $y = $g->compute(['x' => $x, 'v' => $v])[0];
    $same = json_encode(vals($x)) === '[1,2,3,4,5,6,7,8]';
    $ok = $ok && $same && json_encode(vals($y)) === '[1,2,3,100,200,6,7,8]';
    echo "$kind: y ", json_encode(vals($y)), ', x ', $same ? 'unchanged' : 'CHANGED ' . json_encode(vals($x)), "\n";
    $g->computeInto(['y' => $x], ['x' => $x, 'v' => $v]);   // into the input itself
    echo "$kind: x after computeInto over it ", json_encode(vals($x)), "\n";
    $ok = $ok && json_encode(vals($x)) === '[1,2,3,100,200,6,7,8]';
}
echo $ok ? "every target as expected\n" : "NOT AS EXPECTED\n";
?>
--EXPECTF--
cpu: y [1,2,3,100,200,6,7,8], x unchanged
cpu: x after computeInto over it [1,2,3,100,200,6,7,8]
%Aevery target as expected
