--TEST--
placement (memory round, step 3): temporary memory is a guess before a graph has run and what its backend measured after; a guess does not refuse a run
(only what stays between runs must fit: the backend's recovery handles a real shortage), and a stage whose weights alone do not fit is refused
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Skein\Project;
[$g, $in] = oom_graph(16384);   // values of about 512 MB, 64 MB of weights
$mb = fn($b) => round($b / 1048576);

// a card the placement may use 800 MB of (570 MB of it the backend keeps for itself): the weights fit, the guess of the values (about 1 GB) does not: the run is tried, and runs there
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => '800M']]);
$before = $p->placement($g, $in)['stages'][0];
echo "before: ", $before['target'], " ", $before['temporary_source'], " relaxed ", $before['relaxed'] ? "yes" : "no", " guess > 800M: ", $before['temporary'] > (800 << 20) ? "yes" : "no", "\n";
echo "value: ", $p->compute($g, $in)[0]->toArray()[0][0], "\n";
$after = $p->placement($g, $in)['stages'][0];
echo "after: ", $after['target'], " ", $after['temporary_source'], "\n";
echo "measured below the guess: ", $after['temporary'] < $after['temporary_guess'] ? "yes" : "no", "\n";
echo "measured above the values (512 MB): ", $mb($after['temporary']) >= 512 ? "yes" : "no", "\n";
echo "stable is the weights: ", $mb($after['stable']), " MB\n";
// planned again at the same size, the measured figure is the plan's
$again = $p->placement($g, $in)['stages'][0];
echo "same again: ", $again['temporary'] === $after['temporary'] ? "yes" : "no", "\n";

// a card the weights do not fit (what the backend keeps for itself leaves nothing): refused whatever the guess
$p2 = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => '300M']]);
try { $p2->compute($g, $in); echo "ran\n"; } catch (Skein\DoesNotFitException) { echo "refused\n"; }
?>
--EXPECT--
before: ggml:ggml-cuda:0 guess relaxed yes guess > 800M: yes
value: 1024
after: ggml:ggml-cuda:0 measured
measured below the guess: yes
measured above the values (512 MB): yes
stable is the weights: 64 MB
same again: yes
refused
