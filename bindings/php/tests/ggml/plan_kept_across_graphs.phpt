--TEST--
ggml: a Graph made again for the same recipe, in a loop, finds the plan of the one before (the default project's placed plan too): no plan is built nor placed again
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip needs ggml'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{BroadcastTo, Cast, Graph, Project};
$p = Project::default();
$mk = fn() => new Graph([new Cast(new BroadcastTo(1.0, [512]), DType::Float32)]);
for ($i = 0; $i < 5; $i++) $p->compute($mk());   // (each graph is gone when its compute returns)
$g = $mk();
$p->compute($g);
$pl = $p->stats($g)['plans'];
echo count($pl), " plan; runs on it: ", $pl[0]['runs'], "; found by graphs made after the first: ", $pl[0]['plan_cache_hits'], "\n";
?>
--EXPECT--
1 plan; runs on it: 6; found by graphs made after the first: 5
