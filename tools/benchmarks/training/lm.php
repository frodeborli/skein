<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* lm.php <model dir> <B> <T> <precision BFloat16|Float16|Float32> <ckpt on|off|auto> <steps> <full|lora> [backend ggml|pjrt]
 * Training throughput of a causal LM: full fine-tune through the Trainer (Float32 master weights, AdamW), or LoRA (rank 8, alpha 16, on
 * q_proj and v_proj, base weights in the given precision) through the optimizer's graph as examples/finetune_lora.php does. The same token
 * data as lm.py: row b position i = (b * 7919 + i * 31 + 3) % vocab. Prints compile (first step) time, then the steady steps' tokens/s.
 * MATMUL=medium: the Trainer's settings matmulPrecision (Float32 training is 'high' by default; 'medium' is BF16 autocast). */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{CrossEntropy, Input, Reduction};
use Skein\train\{AdamW, Lora, Rng, Trainer};

[$_, $dir, $B, $T, $prec, $ckpt, $steps, $kind] = $argv;
[$B, $T, $steps] = [(int)$B, (int)$T, (int)$steps];
$backend = $argv[8] ?? 'ggml';
$dtype = constant(DType::class . "::$prec");
$vocab = json_decode(file_get_contents("$dir/config.json"), true)['vocab_size'];
$rows = [];
for ($b = 0; $b < $B; $b++) { $r = []; for ($i = 0; $i <= $T; $i++) $r[] = ($b * 7919 + $i * 31 + 3) % $vocab; $rows[] = $r; }
$batch = Skein\text\next_token_batch($rows);
$devices = $backend === 'ggml' ? ['ggml:' . (getenv('DEV') ?: 'ggml-cuda:0')] : null;   /* DEV=ggml-vulkan:0: another device */

if ($kind === 'full') {
    $t = new Trainer(Skein\models\load($dir), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-5),
        precision: $dtype, devices: $devices, backend: $backend === 'pjrt' ? 'pjrt' : null,
        checkpointLayers: ['on' => true, 'off' => false, 'auto' => null][$ckpt], settings: getenv('MATMUL') ? ['matmulPrecision' => getenv('MATMUL')] : []);
    $step = fn() => $t->step($batch)->value;
} else {
    $m = Skein\models\load($dir, $dtype);
    $lora = new Lora($m->weights, ['q_proj', 'v_proj'], rank: 8, alpha: 16.0);
    $lora->init(new Rng(0));
    $m->adapter = $lora;
    if ($ckpt === 'on') $m->checkpointLayers = true;
    $logits = $m->forward($T, $B)->outputs['logits'];
    $targets = new Input('targets', DType::Int64, [$B, $T]);
    $opt = new AdamW(1e-4, weightDecay: 0.0);
    $pr = $backend === 'pjrt' ? new Skein\Project(backend: 'pjrt') : new Skein\Project(backend: 'auto', options: ['devices' => $devices]);
    $opt->project = $pr;
    $g = $opt->graph(new CrossEntropy($logits, $targets, Reduction::Mean), $lora->inputs);
    [$values, $state] = [$lora->values, $opt->state($lora->values)];
    $n = 0;
    $step = function () use ($opt, $g, &$values, &$state, &$n, $batch) { return $opt->step($g, $values, $state, ++$n, $batch)->value; };
}
$t0 = microtime(true); $l0 = $step(); $first = microtime(true) - $t0;
for ($i = 0; $i < 2; $i++) $step();   /* (warm) */
$t0 = microtime(true);
$ls = [];
for ($i = 0; $i < $steps; $i++) $ls[] = $l = $step();
echo 'losses ', implode(' ', array_map(fn($x) => sprintf('%.4f', $x), $ls)), "\n";
$dt = microtime(true) - $t0;
printf("skein %s %s B=%d T=%d %s%s ckpt=%s: first step %.2f s (loss %.4f), %d steps %.3f s/step, %.0f tokens/s (loss %.4f)\n",
    basename($dir), $kind, $B, $T, $prec, getenv('MATMUL') ? ' ' . getenv('MATMUL') : '', $ckpt, $first, $l0, $steps, $dt / $steps, $B * $T * $steps / $dt, $l);
if (isset($t) && getenv("EXPLAIN")) foreach ($t->placement()["explain"] ?? [] as $e) echo "  $e\n";
if (getenv('STATS')) {
    $pr = isset($t) ? $t->project : $pr; $gg = isset($t) ? (fn() => end($this->graphs))->call($t) : $g;
    echo json_encode($pr->stats($gg), JSON_PRETTY_PRINT), "\n", $pr->explain(), "\n";
}
