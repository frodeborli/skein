--TEST--
Skein\Project: graphs placed over several devices are arranged together (step 8): a simulated three-graph workflow on a 64 MB card and the CPU; the model that runs most per round gets the card first; one that does not fit next to it is swapped onto the card or runs on the CPU, whichever costs less per round (a fast link: swapping; a slow one: the CPU); explain() gives the numbers
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php
ini_set('memory_limit', '512M');
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use function Skein\matmul;
function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
function chain(int $layers): Graph { $h = new Input('x', DType::Float32, ['n', 1024]); for ($i = 0; $i < $layers; $i++) $h = matmul($h, zeros([1024, 1024])) + 1.0; return (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]); }
$sim = [
    'cuda24' => ['kind' => 'cuda', 'memory' => '64M', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
$p = new Project();
$o = ['devices' => ['cuda24', 'host'], 'simulate' => $sim];
$g = ['clip' => $p->attach(chain(3)->withBackend('auto', $o), 'clip'), 'unet' => $p->attach(chain(10)->withBackend('auto', $o), 'unet'), 'vae' => $p->attach(chain(5)->withBackend('auto', $o), 'vae')];
$show = function () use ($g) { foreach ($g as $n => $x) { $pl = $x->placement(); echo "  $n: ", implode(' > ', array_map(fn($s) => "{$s['device']}(" . ($s['op_counts']['matmul'] ?? 0) . ')', $pl['stages'])), "\n"; } };
foreach ($g as $x) $x->placement();   // (each registers)
echo "no hints:\n"; $show();
$p->setRunsPerRound('unet', 30); $p->setRunsPerRound('vae', 1); $p->setRunsPerRound('clip', 1);
echo "unet 30, vae 1, clip 1:\n"; $show();
$p->setRunsPerRound('vae', 50);
echo "vae 50:\n"; $show();
echo preg_replace("/.*?(Arranged.*?)\n\n.*/s", "\$1", $p->explain()), "\n";
// the same over a slow link (0.05 GB/s): moving a model on and off costs more than running it on the CPU
$sim['cuda24']['link_gbps'] = 0.05;
$p2 = new Project();
$o2 = ['devices' => ['cuda24', 'host'], 'simulate' => $sim];
$g2 = ['unet' => $p2->attach(chain(10)->withBackend('auto', $o2), 'unet'), 'vae' => $p2->attach(chain(5)->withBackend('auto', $o2), 'vae'), 'clip' => $p2->attach(chain(3)->withBackend('auto', $o2), 'clip')];
$p2->setRunsPerRound('unet', 30); $p2->setRunsPerRound('vae', 1); $p2->setRunsPerRound('clip', 1);
foreach ($g2 as $x) $x->placement();
echo "slow link:\n"; foreach ($g2 as $n => $x) { $pl = $x->placement(); echo "  $n: ", implode(' > ', array_map(fn($s) => "{$s['device']}(" . ($s['op_counts']['matmul'] ?? 0) . ')', $pl['stages'])), "\n"; }
echo preg_replace("/.*?(Arranged.*?)\n\n.*/s", "\$1", $p2->explain()), "\n";
?>
--EXPECT--
no hints:
  clip: cuda24(3)
  unet: cuda24(10)
  vae: host(5)
unet 30, vae 1, clip 1:
  clip: cuda24(3)
  unet: cuda24(10)
  vae: cuda24(5)
vae 50:
  clip: cuda24(3)
  unet: cuda24(10)
  vae: cuda24(5)
Arranged (graphs placed over several devices; the fast devices go to the models that run most, then to the higher rank)
  'vae' (normal, 50 runs per round (given)): all of it (20 MB) on cuda24
  'unet' (normal, 30 runs per round (given)): all of it (40 MB) on cuda24
  'clip' (normal, 1 run per round (given)): by the estimates it does not fit next to the models before it on cuda24 (it needs up to 12 MB there, 834 KB is left). On host: about 3.1 ms more per round (1 run at 3.2 ms instead of 0.1 ms). Swapping: about 1.0 ms per round (1 swap of 23 MB: its weights and state, and those of the models it pushes off, at 24 GB/s, the device's link). Chose swapping: it gets cuda24 when it runs
slow link:
  unet: cuda24(10)
  vae: cuda24(5)
  clip: host(3)
Arranged (graphs placed over several devices; the fast devices go to the models that run most, then to the higher rank)
  'unet' (normal, 30 runs per round (given)): all of it (40 MB) on cuda24
  'vae' (normal, 1 run per round (given)): all of it (20 MB) on cuda24
  'clip' (normal, 1 run per round (given)): none on cuda24: its budget holds 'unet', 'vae', which run more often or rank higher; the rest (12 MB) on host. On host: about 3.1 ms more per round (1 run at 3.2 ms instead of 0.1 ms). Swapping: about 493 ms per round (1 swap of 23 MB: its weights and state, and those of the models it would push off, at 0.05 GB/s, the device's link). Chose host: nothing is moved between its turns
