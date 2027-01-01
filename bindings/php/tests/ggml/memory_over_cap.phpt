--TEST--
memory limits are guidance: a cap below stable + temporary memory but above what stays (the weights and the backend's own memory) runs, and what the device holds between runs is no more than the cap (the graph buffer ggml keeps is given back after the run); a cap below what stays is refused. Before, the cap was checked against the guess of temporary memory and the run refused. Measured as what this process holds on the device (oom_held()), not the card's free memory, which another process on a shared card moves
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
[$g, $in] = oom_graph(16384);   // weights 64 MB; its values about a gigabyte
$dev = ['ggml:ggml-cuda:0'];
(new Project(backend: 'auto', options: ['devices' => $dev]))->compute(...oom_graph(16));   // (the device's own memory taken: a run's start-up is not measured below)
gc_collect_cycles();

$h0 = oom_held();
$p = new Project(backend: 'auto', options: ['devices' => $dev]);
$p->compute($g, $in);
$st = $p->placement($g, $in)['stages'][0];
$uncapped = oom_held() - $h0;   // (what the device holds after a run when nothing limits it)
unset($p); gc_collect_cycles();
$stays = $st['workspace'] + $st['stable'];
$cap = (int)(($stays + $uncapped) / 2);   // over what stays, under what a run holds
echo "the run holds more than the cap: ", $uncapped > $cap ? "yes" : "no ($uncapped of $cap)", "\n";

$h0 = oom_held();
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => $cap]]);
$first = $p->placement($g, $in)['stages'][0];
echo "planned: relaxed ", $first['relaxed'] ? "yes" : "no", "\n";
foreach ([1, 2] as $run) {
    echo "run $run: ", $p->compute($g, $in)[0]->toArray()[0][0], "\n";
    $held = oom_held() - $h0;
    echo "held between runs within the cap: ", $held <= $cap + (16 << 20) ? "yes" : "no ($held of $cap)", "\n";
}
$after = $p->placement($g, $in)['stages'][0];
echo "measured ", $after['temporary_source'], ", relaxed ", $after['relaxed'] ? "yes" : "no", "\n";
unset($p); gc_collect_cycles();

// a project's budget on the device is the same: guidance for what stays
$p = new Project("ggml:ggml-cuda:0=$cap");
echo "budget: ", $p->compute($g, $in)[0]->toArray()[0][0], "\n";
$held = oom_held() - $h0;
echo "budget: held between runs within it: ", $held <= $cap + (16 << 20) ? "yes" : "no ($held of $cap)", "\n";
unset($p); gc_collect_cycles();
$p = new Project("ggml:ggml-cuda:0=" . (int)($st["stable"] / 2));   // (below the weights)
try { $p->compute($g, $in); echo "budget: ran\n"; } catch (Skein\DoesNotFitException) { echo "budget: refused\n"; }
unset($p); gc_collect_cycles();

// what stays does not fit: refused, whatever the temporary memory
$small = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => (int)($st['workspace'] / 2)]]);
try { $small->compute($g, $in); echo "ran\n"; } catch (Skein\DoesNotFitException) { echo "refused\n"; }
?>
--EXPECT--
the run holds more than the cap: yes
planned: relaxed yes
run 1: 1024
held between runs within the cap: yes
run 2: 1024
held between runs within the cap: yes
measured measured, relaxed yes
budget: 1024
budget: held between runs within it: yes
budget: refused
refused
