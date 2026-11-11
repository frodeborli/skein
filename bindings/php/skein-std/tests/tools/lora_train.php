<?php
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

[$_, $dir, $out] = $argv + [null, null, null];
$backend = $argv[3] ?? 'pjrt-cuda:0';
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$steps = (int)(getenv('SKEIN_LORA_STEPS') ?: $cfg['steps']); $T = $cfg['seq'];   // (SKEIN_LORA_STEPS: fewer steps, a profile)
$ids = array_values(unpack('l*', file_get_contents("$out/tokens.bin", false, null, 0, 4 * ($steps * $T + 1))));

$dt = ($cfg['dtype'] ?? 'float32') === 'bfloat16' ? DType::BFloat16 : DType::Float32;   // the dtype of torch.json's run: Float32, or a BFloat16 base (the adapters Float32)
$m = Skein\models\load($dir, $dt);
$lora = new Lora($m->weights, explode(',', $cfg['targets']), $cfg['rank'], (float)$cfg['alpha']);
$lora->fromPeft("$out/init/adapter_model.safetensors");
$m->adapter = $lora;
$loss = Skein\cross_entropy(Skein\slice($m->forward($T)->outputs['logits'], [[0, $T]]), new Input('targets', DType::Int64, [$T]));
$opt = new AdamW($cfg['lr'], 0.9, 0.999, 1e-8, 0.0);
$g = $opt->graph($loss, $lora->inputs);
if ($backend === 'reference') $g = $g->withBackend('reference');
elseif (str_starts_with($backend, 'pjrt-')) { [$d, $prec] = explode('@', $backend . '@highest'); $g = $g->withBackend('pjrt', ['device' => $d, 'precision' => $prec]); }
else $g = $g->withBackend('ggml', ['device' => $backend]);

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
    $losses[] = $opt->step($g, $vals, $st, $s + 1, ['tokens' => $i64(array_slice($x, 0, $T)), 'targets' => $i64(array_slice($x, 1))]);
    if ($s % 50 === 0) fprintf(STDERR, "step %d loss %.4f\n", $s, $losses[$s]);
}
$tps = ($steps - 10) * $T / (microtime(true) - $t0);
$label = str_replace([':', '@'], ['', '-'], $backend);
file_put_contents("$out/skein.$label.json", json_encode(['loss' => $losses, 'tokens_per_s' => $tps, 'first_step_s' => $tc, 'backend' => $backend]));
/* the trained adapter in PEFT's names */
$h = []; $data = '';
foreach ($vals as $name => $t) {
    $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    [$_, $rest] = explode('.', $name, 2);
    $module = substr($rest, 0, -2);
    $k = substr($rest, -1);
    $b = Skein\contiguous($t)->compute()->buffer->toString();
    $h["base_model.model.$module.lora_$k.weight"] = ['dtype' => 'F32', 'shape' => $t->shape->toArray(), 'data_offsets' => [strlen($data), strlen($data) + strlen($b)]];
    $data .= $b;
}
$j = json_encode($h); $j .= str_repeat(' ', (8 - strlen($j) % 8) % 8);
file_put_contents("$out/skein-final.$label.safetensors", pack('P', strlen($j)) . $j . $data);
printf("skein %s: loss %.4f -> %.4f, %.0f tokens/s, first step %.1f s\n", $backend, $losses[0], end($losses), $tps, $tc);
