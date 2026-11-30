--TEST--
Round 99: explain() says when a device's budget is more than it had free when Skein found it (the test backend's test:0 reports 3 MiB free), and leaves the placement as it was
--SKIPIF--
<?php if (!extension_loaded('skein_test') || !isset(Skein\backends()['test'])) die('skip needs the skein_test backend'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . "/../../helpers.inc";
$say = function (Skein\Project $p) {
    $n = 0;
    foreach (explode("\n", $p->explain()) as $l) if (str_contains($l, 'had free when Skein found it')) { echo trim($l), "\n"; $n++; }
    if (!$n) echo "(no note)\n";
};
$say(new Skein\Project('test:test:0=1G'));    // past the 3 MiB free
$say(new Skein\Project('test:test:0=2M'));    // within it
$p = new Skein\Project('test:test:0=1G');
$g = new Skein\Graph(['y' => new Skein\Add(new Skein\Input('x', Buffers\DType::Float64, [3]), 1)]);
$r = $p->compute($g, ['x' => T(Buffers\DType::Float64, [3], [1, 2, 3])]);
echo json_encode($r[0]->jsonSerialize()), "\n";   // (the test backend's answer: the sum of the inputs' first elements, 1 input, 0 params)
?>
--EXPECT--
Its budget (1.00 GB) is more than the device had free when Skein found it (3 MB; other processes use the rest): the placement is not changed by this, and a run that needs more than is free fails out of memory there.
(no note)
[1,1,0]
