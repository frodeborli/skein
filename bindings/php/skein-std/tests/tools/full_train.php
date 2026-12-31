<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$tBuild = microtime(true);
/**
 * Full fine-tuning with Skein in BF16 mixed precision: the run of full_torch.py (the same model, tokens and AdamW): Float32 master weights (Parameters),
 * the products in BFloat16 as torch.autocast has them (CausalLM::$productDtype), everything else Float32; one compiled training-step graph. On pjrt
 * the parameters and moments live on the device, updated in place there (AdamW::step(): computeInto, donated buffers). Writes <out>/skein.<label>.json.
 * Run: php -d extension=... full_train.php <model dir> <out dir of full_torch.py> [backend: pjrt-cuda:0]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\train\{AdamW, Parameters};
use Skein\{CrossEntropy, Reduction, Slice};

[$_, $dir, $out] = $argv + [null, null, null];
$backend = $argv[3] ?? 'pjrt-cuda:0';
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$steps = (int)(getenv('SKEIN_FULL_STEPS') ?: $cfg['steps']); $T = $cfg['seq'];
$ids = array_values(unpack('l*', file_get_contents("$out/tokens.bin", false, null, 0, 4 * ($steps * $T + 1))));
$P = new Parameters($dir);
$m = Skein\models\load($dir, DType::Float32, weights: $P);
$m->scanLayers = getenv('SKEIN_SCAN') === '1';   /* (SKEIN_SCAN=1: the layers as one loop: the development mode, with XLA's autotune cache) */
$m->checkpointLayers = getenv('SKEIN_CHECKPOINT') === '1';   /* (SKEIN_CHECKPOINT=1: activation checkpointing) */
$m->productDtype = DType::BFloat16;
$loss = new CrossEntropy(new Slice($m->forward($T)->outputs['logits'], [[0, $T]]), new Input('targets', DType::Int64, [$T]), Reduction::from(getenv('SKEIN_LOSS_REDUCTION') ?: 'mean'));   /* (SKEIN_LOSS_REDUCTION=sum: a changed program, for the compile measurements) */
$opt = new AdamW($cfg['lr'], 0.9, 0.999, 1e-8, 0.0);
$g = $opt->graph($loss, $P->inputs);
if ($backend === 'reference') $pr = new Skein\Project(backend: 'reference');
elseif (str_starts_with($backend, 'pjrt-')) { [$d, $prec] = explode('@', $backend . '@highest'); $pr = new Skein\Project(backend: 'pjrt', options: ['device' => $d, 'matmul_precision' => $prec, 'cache' => getenv('SKEIN_PJRT_CACHE') !== '0']); }   /* (SKEIN_PJRT_CACHE=0: compile, not the disk cache) */
else $pr = new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
$opt->project = $pr;
$buildS = microtime(true) - $tBuild;   /* (loading the model and building the training graph: PHP and libskein) */
$i64 = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$vals = $P->values; $st = $opt->state($vals);
if (str_starts_with($backend, 'pjrt-')) {   /* the parameters and moments on the device: AdamW::step() updates them in place there (donated buffers) */
    $dev = new Skein\pjrt\Device(explode('@', $backend)[0]);
    foreach ($vals as $k => $t) $vals[$k] = $t->to($dev);
    foreach ($st as $k => $t) $st[$k] = $t->to($dev);
}
$losses = []; $t0 = $tc = null; $start = microtime(true);
for ($s = 0; $s < $steps; $s++) {
    if ($s === 1) $tc = microtime(true) - $start;
    if ($s === 10) $t0 = microtime(true);
    $x = array_slice($ids, $s * $T, $T + 1);
    $losses[] = $opt->step($g, $vals, $st, $s + 1, ['tokens' => $i64(array_slice($x, 0, $T)), 'targets' => $i64(array_slice($x, 1))])->value;
    if ($s % 50 === 0) fprintf(STDERR, "step %d loss %.4f\n", $s, $losses[$s]);
}
$tps = ($steps - 10) * $T / (microtime(true) - $t0);
$label = str_replace([':', '@'], ['', '-'], $backend);
file_put_contents("$out/skein.$label.json", json_encode(['loss' => $losses, 'tokens_per_s' => $tps, 'first_step_s' => $tc, 'backend' => $backend]));
$xla = 0.0; foreach ($pr->stats($g)['plans'] as $pl) $xla += ($pl['backend_info']['xla_ms'] ?? 0) / 1000;
printf("skein %s: loss %.4f -> %.4f, %.0f tokens/s, first step %.1f s (XLA's compile %.1f s), building the graph %.1f s%s\n", $backend, $losses[0], end($losses), $tps, $tc, $xla, $buildS, $m->scanLayers ? ', layers as a scan' : '');
