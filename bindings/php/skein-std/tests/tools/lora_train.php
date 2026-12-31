<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$tBuild = microtime(true);
/**
 * LoRA fine-tuning with Skein: the run of lora_torch.py (same model, tokens, initial adapter, AdamW) on a backend, one compiled training-step graph (loss,
 * the adapters' gradients, AdamW). Writes <out>/skein.<label>.json (the loss of every step, tokens/s, compile time) and <out>/skein-final.<label>.safetensors
 * (the trained adapter, PEFT's names).
 * Run: php -d extension=... lora_train.php <model dir> <out dir of lora_torch.py> [backend: pjrt-cuda:0 (default), pjrt-cuda:0@default, reference, ggml-cuda:0]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\train\{AdamW, Lora};
use Skein\{Contiguous, CrossEntropy, Reduction, Slice};

[$_, $dir, $out] = $argv + [null, null, null];
$backend = $argv[3] ?? 'pjrt-cuda:0';
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$steps = (int)(getenv('SKEIN_LORA_STEPS') ?: $cfg['steps']); $T = $cfg['seq'];   // (SKEIN_LORA_STEPS: fewer steps, a profile)
$ids = array_values(unpack('l*', file_get_contents("$out/tokens.bin", false, null, 0, 4 * ($steps * $T + 1))));

$dt = ($cfg['dtype'] ?? 'float32') === 'bfloat16' ? DType::BFloat16 : DType::Float32;   // the dtype of torch.json's run: Float32, or a BFloat16 base (the adapters Float32)
$m = Skein\models\load($dir, $dt);
$m->scanLayers = getenv('SKEIN_SCAN') === '1';   /* (SKEIN_SCAN=1: the layers as one loop: the development mode, with XLA's autotune cache) */
$m->checkpointLayers = getenv('SKEIN_CHECKPOINT') === '1';   /* (SKEIN_CHECKPOINT=1: activation checkpointing) */
$lora = new Lora($m->weights, explode(',', $cfg['targets']), $cfg['rank'], (float)$cfg['alpha'], stack: $m->scanLayers || $m->checkpointLayers);   /* (a scan: the layers' adapters stacked) */
$lora->fromPeft("$out/init/adapter_model.safetensors");
$m->adapter = $lora;
$loss = new CrossEntropy(new Slice($m->forward($T)->outputs['logits'], [[0, $T]]), new Input('targets', DType::Int64, [$T]), Reduction::from(getenv('SKEIN_LOSS_REDUCTION') ?: 'mean'));   /* (SKEIN_LOSS_REDUCTION=sum: a changed program, for the compile measurements) */
$opt = new AdamW($cfg['lr'], 0.9, 0.999, 1e-8, 0.0);
$g = $opt->graph($loss, $lora->inputs);
if ($backend === 'reference') $pr = new Skein\Project(backend: 'reference');
elseif (str_starts_with($backend, 'pjrt-')) { [$d, $prec] = explode('@', $backend . '@highest'); $pr = new Skein\Project(backend: 'pjrt', options: ['device' => $d, 'matmul_precision' => $prec, 'cache' => getenv('SKEIN_PJRT_CACHE') !== '0']); }   /* (SKEIN_PJRT_CACHE=0: compile, not the disk cache) */
else $pr = new Skein\Project(backend: 'ggml', options: ['device' => $backend]);
$opt->project = $pr;

$buildS = microtime(true) - $tBuild;   /* (loading the model and building the training graph: PHP and libskein) */
$i64 = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$vals = $lora->values; $st = $opt->state($vals);
if (str_starts_with($backend, 'pjrt-')) {   /* the adapters and moments on the device: AdamW::step() updates them in place there (donated buffers) */
    $dev = new Skein\pjrt\Device(explode('@', $backend)[0]);
    foreach ($vals as $k => $t) $vals[$k] = $t->to($dev);
    foreach ($st as $k => $t) $st[$k] = $t->to($dev);
}
$losses = []; $t0 = $tc = null;
$start = microtime(true);
for ($s = 0; $s < $steps; $s++) {
    if ($s === 1) $tc = microtime(true) - $start;   // (the first step: compile and upload)
    if ($s === 10) $t0 = microtime(true);
    $x = array_slice($ids, $s * $T, $T + 1);
    $losses[] = $opt->step($g, $vals, $st, $s + 1, ['tokens' => $i64(array_slice($x, 0, $T)), 'targets' => $i64(array_slice($x, 1))])->value;
    if ($s % 50 === 0) fprintf(STDERR, "step %d loss %.4f\n", $s, $losses[$s]);
}
$tps = ($steps - 10) * $T / (microtime(true) - $t0);
$label = str_replace([':', '@'], ['', '-'], $backend);
file_put_contents("$out/skein.$label.json", json_encode(['loss' => $losses, 'tokens_per_s' => $tps, 'first_step_s' => $tc, 'backend' => $backend]));
/* the trained adapter in PEFT's names */
$h = []; $data = '';
$host = array_map(fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()), $vals);
foreach ($lora->peft($host) as $name => $t) {   /* (per module: the layers' adapters are stacked in $vals) */
    $b = Skein\Project::default()->compute(new Contiguous($t))->buffer->toString();
    $h[$name] = ['dtype' => 'F32', 'shape' => $t->shape->toArray(), 'data_offsets' => [strlen($data), strlen($data) + strlen($b)]];
    $data .= $b;
}
$j = json_encode($h); $j .= str_repeat(' ', (8 - strlen($j) % 8) % 8);
file_put_contents("$out/skein-final.$label.safetensors", pack('P', strlen($j)) . $j . $data);
$xla = 0.0; foreach ($pr->stats($g)['plans'] as $pl) $xla += ($pl['backend_info']['xla_ms'] ?? 0) / 1000;
printf("skein %s: loss %.4f -> %.4f, %.0f tokens/s, first step %.1f s (XLA's compile %.1f s), building the graph %.1f s%s\n", $backend, $losses[0], end($losses), $tps, $tc, $xla, $buildS, $m->scanLayers ? ', layers as a scan' : '');
