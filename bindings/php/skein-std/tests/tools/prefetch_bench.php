<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Does data loading stall the training step? Llama 3.2 1B LoRA (BFloat16 base, q_proj/v_proj rank 8, AdamW) on databricks-dolly-15k (JSONL,
 * tokenized, packed rows of 512) on XLA: $steps steps with the batches made between the steps (plain), then $steps with Prefetch (made in the
 * setup_async() waiter while XLA computes). Per mode: ms per step, the data time exposed (between steps) and hidden (during the device's work); the
 * GPU's busy fraction is sampled by nvidia-smi around it (prefetch_bench.sh). Both modes must give the same losses (the same batches).
 * Run: php -d extension=... prefetch_bench.php <model dir> <dolly .jsonl> [steps] [mode: plain|prefetch|both]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\DType;
use Skein\Input;
use Skein\data\{Loader, Prefetch, Tokens};
use Skein\train\{AdamW, Lora};
use Skein\{CrossEntropy, Reduction};

[$_, $dir, $jsonl] = $argv;
$steps = (int)($argv[3] ?? 60);
$modes = ($argv[4] ?? 'both') === 'both' ? ['plain', 'prefetch'] : [$argv[4]];
$T = 512;
$tok = Skein\tokenizers\load($dir);
$t0 = microtime(true);
$rows = array_map(fn($line) => json_decode($line, true, 512, JSON_THROW_ON_ERROR), array_values(array_filter(file($jsonl), 'trim')));   // JSON Lines: one object per line
$docs = array_map(fn($r) => "### Instruction:\n{$r['instruction']}\n" . ($r['context'] !== '' ? "### Context:\n{$r['context']}\n" : '') . "### Response:\n{$r['response']}", $rows);
$tokens = Tokens::encode($docs, $tok, true, $tok->id('<|end_of_text|>'));
fprintf(STDERR, "%d documents, %d tokens, tokenized in %.1f s\n", count($docs), $tokens->total(), microtime(true) - $t0);

$m = Skein\models\load($dir, DType::BFloat16);
$lora = new Lora($m->weights, ['q_proj', 'v_proj'], 8, 16.0);
$lora->init(new Skein\train\Rng(0));
$m->adapter = $lora;
$loss = new CrossEntropy($m->forward($T)->outputs['logits'], new Input('targets', DType::Int64, [$T]), Reduction::Mean, Loader::IGNORE);
$opt = new AdamW(2e-4, 0.9, 0.999, 1e-8, 0.0);
$opt->project = new Skein\Project(backend: 'pjrt', options: ['device' => 'pjrt-cuda:0']);
$g = $opt->graph($loss, $lora->inputs);
$dev = new Skein\pjrt\Device('pjrt-cuda:0');
$res = [];
foreach ($modes as $mode) {
    $vals = array_map(fn($t) => $t->to($dev), $lora->values);
    $st = array_map(fn($t) => $t->to($dev), $opt->state($lora->values));
    $loader = new Loader($tokens, $T, 0, 1);
    $pf = new Prefetch($loader);
    $losses = []; $exposed = 0.0;
    for ($s = 0; $s < $steps; $s++) {
        if ($s === 5) { $tw = microtime(true); $exposed = 0.0; $pf->exposed = $pf->hidden = 0.0; file_put_contents('php://stderr', "MARK $mode start\n"); }
        if ($mode === 'plain') {
            $td = microtime(true); $b = $loader->next(); $exposed += microtime(true) - $td;
            $losses[] = $opt->step($g, $vals, $st, $s + 1, $b->inputs);
        } else {
            $losses[] = $pf->step(fn($b) => $opt->step($g, $vals, $st, $s + 1, $b->inputs));
        }
    }
    $wall = microtime(true) - $tw;
    file_put_contents('php://stderr', "MARK $mode end\n");
    $n = $steps - 5;
    $res[$mode] = ['ms_per_step' => round(1000 * $wall / $n, 2), 'tokens_per_s' => round($n * $T / $wall), 'data_exposed_ms_per_step' => round(1000 * ($mode === 'plain' ? $exposed : $pf->exposed) / $n, 3),
        'data_hidden_ms_per_step' => round(1000 * ($mode === 'plain' ? 0 : $pf->hidden) / $n, 3), 'loss_first' => $losses[0], 'loss_last' => end($losses), 'losses' => $losses];
}
if (count($res) === 2) $res['same_losses'] = $res['plain']['losses'] === $res['prefetch']['losses'];
foreach ($res as &$r) if (is_array($r)) unset($r['losses']);
echo json_encode($res, JSON_PRETTY_PRINT), "\n";
