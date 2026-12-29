<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Fine-tune Llama 3.2 1B with LoRA on databricks-dolly-15k (JSON Lines, CC BY-SA 3.0) on XLA, with a validation split, checkpoints and resume,
 * then export the merged model to GGUF for llama.cpp.
 *
 *   php -d extension=... examples/finetune_lora.php <model dir> <databricks-dolly-15k.jsonl> <out dir> [steps = 300] [stop after = steps]
 *
 * Run it again with the same out dir to resume from its checkpoint (the same adapters, moments, step and data position).
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\DType;
use Skein\{Graph, Input};
use Skein\data\{Loader, Prefetch, Tokens};
use Skein\train\{AdamW, Checkpoint, Lora, Metrics, Rng, Schedule};
use Skein\{CrossEntropy, Reduction};

[$_, $model, $jsonl, $out] = $argv;
$steps = (int)($argv[4] ?? 300);
$stop = (int)($argv[5] ?? $steps);
$T = 512;
@mkdir($out, 0777, true);

/* data: a prompt template per row (plain PHP reads the JSON Lines; charm/jsonl streams larger files), 2 % of the documents for validation */
$tok = Skein\tokenizers\load($model);
$rows = array_map(fn($line) => json_decode($line, true, 512, JSON_THROW_ON_ERROR), array_values(array_filter(file($jsonl), 'trim')));   // JSON Lines: one object per line
$docs = array_map(fn($r) => "### Instruction:\n{$r['instruction']}\n" . ($r['context'] !== '' ? "### Context:\n{$r['context']}\n" : '') . "### Response:\n{$r['response']}", $rows);
[$train, $val] = Skein\data\split($docs, 0.02, seed: 0);
$eos = $tok->id('<|end_of_text|>');
$loader = new Loader(Tokens::encode($train, $tok, true, $eos), $T, seed: 0);
$valLoader = new Loader(Tokens::encode($val, $tok, true, $eos), $T, shuffle: false);
$prefetch = new Prefetch($loader);

/* the model with LoRA adapters on q_proj and v_proj; one training graph (loss, gradients, AdamW) and one for validation */
$m = Skein\models\load($model, DType::BFloat16);
$lora = new Lora($m->weights, ['q_proj', 'v_proj'], rank: 8, alpha: 16.0);
$lora->init(new Rng(0));
$m->adapter = $lora;
$logits = $m->forward($T)->outputs['logits'];
$targets = new Input('targets', DType::Int64, [$T]);
$opt = new AdamW(2e-4, weightDecay: 0.0);
$schedule = Schedule::warmupCosine(2e-4, 20, $steps, 2e-5);
$pjrt = new Skein\Project(backend: 'pjrt');   // where both graphs run
$opt->project = $pjrt;
$trainGraph = $opt->graph(new CrossEntropy($logits, $targets, Reduction::Mean, Loader::IGNORE), $lora->inputs);
$valGraph = new Graph(['loss' => new CrossEntropy($logits, $targets, Reduction::Sum, Loader::IGNORE)]);

/* start, or resume from the checkpoint */
[$values, $state, $start] = [$lora->values, $opt->state($lora->values), 0];
if (is_file("$out/checkpoint.safetensors")) {
    $c = Checkpoint::load("$out/checkpoint.safetensors");
    [$values, $state, $start] = [$c->values, $c->state, $c->step];
    $prefetch->restore($c->loader());
    foreach ([$trainGraph, $valGraph] as $g) $pjrt->add($g, ...$c->settings());   /* the settings the run had (prefer, matmul precision ...), again */
    echo "resumed at step $start\n";
}
$dev = new Skein\pjrt\Device('pjrt-cuda:0');
$values = array_map(fn($t) => $t->to($dev), $values);
$state = array_map(fn($t) => $t->to($dev), $state);
$log = new Metrics("$out/metrics.jsonl", "$out/tensorboard");
if ($start === 0) {   /* the base model's validation loss */
    $v = Skein\text\evaluate($valGraph, $valLoader, $values, $pjrt);
    $log->log(0, ['val_loss' => $v['loss'], 'val_perplexity' => $v['perplexity']]);
    printf("step 0: validation loss %.4f, perplexity %.2f (%d validation targets)\n", $v['loss'], $v['perplexity'], $v['targets']);
}

for ($s = $start; $s < min($steps, $stop); $s++) {
    $opt->lr = $schedule->lr($s);
    $loss = $prefetch->step(fn($batch) => $opt->step($trainGraph, $values, $state, $s + 1, $batch->inputs));
    $log->log($s + 1, ['loss' => $loss->value, 'lr' => $opt->lr]);
    if (($s + 1) % 100 === 0 || $s + 1 === $steps) {
        $v = Skein\text\evaluate($valGraph, $valLoader, $values, $pjrt);
        $log->log($s + 1, ['val_loss' => $v['loss'], 'val_perplexity' => $v['perplexity']]);
        printf("step %d: loss %.4f, validation loss %.4f, perplexity %.2f\n", $s + 1, $loss->value, $v['loss'], $v['perplexity']);
        Checkpoint::save($values, "$out/checkpoint.safetensors", $s + 1, $state, null, $opt, loader: $prefetch->state(), policy: end($pjrt->stats($trainGraph)['plans'])['policy']);
    }
}
if ($s < $steps) {   /* (stopped early: the checkpoint of the steps run here; none ran: the one there is) */
    if ($s > $start) Checkpoint::save($values, "$out/checkpoint.safetensors", $s, $state, null, $opt, loader: $prefetch->state(), policy: end($pjrt->stats($trainGraph)['plans'])['policy']);
    exit("stopped at step $s: run again to resume\n");
}

/* the adapters merged into the base weights, as GGUF (Q8_0) for llama.cpp; PEFT's adapter file too */
$host = array_map(fn($t) => $t->to(Buffers\CpuDevice::get()), $values);
Skein\safetensors\save($lora->peft($host), "$out/adapter_model.safetensors");
Skein\gguf\export($m->weights->withTensors($lora->merged($host)), $model, "$out/model-q8_0.gguf", 'q8_0', 'Llama 3.2 1B dolly LoRA');
echo "wrote $out/model-q8_0.gguf\n";
