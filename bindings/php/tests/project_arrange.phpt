--TEST--
Skein\Project: graphs placed over several devices are arranged together (step 8): a simulated three-graph workflow on a 64 MB card and the CPU; the model that runs most per round gets the card first, the next what is left, one that does not fit runs on the CPU; changing the runs per round rearranges them, and explain() gives the reason per model
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php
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
?>
--EXPECT--
no hints:
  clip: cuda24(3)
  unet: cuda24(10)
  vae: host(5)
unet 30, vae 1, clip 1:
  clip: cuda24(3)
  unet: cuda24(10)
  vae: host(5)
vae 50:
  clip: host(3)
  unet: cuda24(10)
  vae: cuda24(5)
Arranged (graphs placed over several devices; the fast devices go to the models that run most, then to the higher rank)
  'vae' (normal, 50 runs per round (given)): all of it (20 MB) on cuda24
  'unet' (normal, 30 runs per round (given)): all of it (40 MB) on cuda24
  'clip' (normal, 1 run per round (given)): none on cuda24: its budget holds 'vae', 'unet', which run more often or rank higher; the rest (12 MB) on host, where it runs more slowly but nothing is moved between its turns
