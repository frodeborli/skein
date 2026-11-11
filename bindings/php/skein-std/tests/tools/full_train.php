<?php
/**
 * Full fine-tuning with Skein in BF16 mixed precision: the run of full_torch.py (the same model, tokens and AdamW): Float32 master weights (Parameters),
 * the products in BFloat16 as torch.autocast has them (CausalLM::$productDtype), everything else Float32; one compiled training-step graph. With
 * SKEIN_FULL_INTO=1 the step writes the parameters and moments into their own tensors (computeInto: the in-place update the pjrt backend may run with
 * donated buffers). Writes <out>/skein.<label>.json.
 * Run: php -d extension=... full_train.php <model dir> <out dir of full_torch.py> [backend: pjrt-cuda:0]
 */
require __DIR__ . '/../../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\train\{AdamW, Parameters};

[$_, $dir, $out] = $argv + [null, null, null];
$backend = $argv[3] ?? 'pjrt-cuda:0';
$cfg = json_decode(file_get_contents("$out/torch.json"), true);
$steps = (int)(getenv('SKEIN_FULL_STEPS') ?: $cfg['steps']); $T = $cfg['seq'];
$ids = array_values(unpack('l*', file_get_contents("$out/tokens.bin", false, null, 0, 4 * ($steps * $T + 1))));
$P = new Parameters($dir);
$m = Skein\models\load($dir, DType::Float32, weights: $P);
$m->productDtype = DType::BFloat16;
$loss = Skein\cross_entropy(Skein\slice($m->forward($T)->outputs['logits'], [[0, $T]]), new Input('targets', DType::Int64, [$T]));
$opt = new AdamW($cfg['lr'], 0.9, 0.999, 1e-8, 0.0);
$g = $opt->graph($loss, $P->inputs);
if ($backend === 'reference') $g = $g->withBackend('reference');
elseif (str_starts_with($backend, 'pjrt-')) { [$d, $prec] = explode('@', $backend . '@highest'); $g = $g->withBackend('pjrt', ['device' => $d, 'precision' => $prec]); }
else $g = $g->withBackend('ggml', ['device' => $backend]);
$into = (bool)getenv('SKEIN_FULL_INTO');
$i64 = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$vals = $P->values; $st = $opt->state($vals);
if ($into && str_starts_with($backend, 'pjrt-')) {   /* the parameters and moments on the device, updated in place from then on */
    $dev = new Skein\pjrt\Device(explode('@', $backend)[0]);
    foreach ($vals as $k => $t) $vals[$k] = $t->to($dev);
    foreach ($st as $k => $t) $st[$k] = $t->to($dev);
}
$losses = []; $t0 = $tc = null; $start = microtime(true);
for ($s = 0; $s < $steps; $s++) {
    if ($s === 1) $tc = microtime(true) - $start;
    if ($s === 10) $t0 = microtime(true);
    $x = array_slice($ids, $s * $T, $T + 1);
    $data = ['tokens' => $i64(array_slice($x, 0, $T)), 'targets' => $i64(array_slice($x, 1))];
    if ($into) {
        $lossT = (new Buffer(4))->view(DType::Float32, []);
        $dest = ['loss' => $lossT];
        foreach ($vals as $k => $t) { $dest[$k] = $t; $dest["m.$k"] = $st["m.$k"]; $dest["v.$k"] = $st["v.$k"]; }
        $g->computeInto($dest, $vals + $st + $data + ['adamw.step' => Buffer::fromString(pack('g', (float)($s + 1)))->view(DType::Float32, [])]);
        $losses[] = (float)$lossT->value;
    } else {
        $losses[] = $opt->step($g, $vals, $st, $s + 1, $data);
    }
    if ($s % 50 === 0) fprintf(STDERR, "step %d loss %.4f\n", $s, $losses[$s]);
}
$tps = ($steps - 10) * $T / (microtime(true) - $t0);
$label = str_replace([':', '@'], ['', '-'], $backend) . ($into ? '-into' : '');
file_put_contents("$out/skein.$label.json", json_encode(['loss' => $losses, 'tokens_per_s' => $tps, 'first_step_s' => $tc, 'backend' => $backend]));
printf("skein %s%s: loss %.4f -> %.4f, %.0f tokens/s, first step %.1f s\n", $backend, $into ? ' (into)' : '', $losses[0], end($losses), $tps, $tc);
