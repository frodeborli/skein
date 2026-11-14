<?php
/**
 * Train a tiny Llama (tests/data/llama-tiny, 2 layers) on a short repeated text on every target this machine has, and on a split over all of
 * them, and print how far each run got. Each target trains in the dtype training_precision() measures for it (BFloat16, Float16 with a loss
 * scaler, or Float32), with Float32 master weights; the runs should end at about the same loss, whatever the devices.
 *
 *   SKEIN_PLUGIN_PATH=.../libskein-backend-ggml.so php -d extension=... examples/train_tiny.php [steps = 40]
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\Input;
use Skein\train\{AdamW, Parameters, Schedule};
use function Skein\models\load;

$steps = (int)($argv[1] ?? 40);
$dir = __DIR__ . '/../tests/data/llama-tiny';
$ids = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$text = [5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23];
$data = ['tokens' => $ids($text), 'targets' => $ids(array_slice($text, 1))];

$targets = ['reference' => ['reference', []]];
foreach (Skein\backends()['ggml'] ?? [] as $d) $targets[$d] = ['ggml', ['device' => $d]];
if (count($targets) > 2) $targets['split over ' . implode(', ', array_keys(array_slice($targets, 1)))] = ['auto', ['devices' => array_map(fn($d) => "ggml:$d", array_keys(array_slice($targets, 1)))]];

foreach ($targets as $name => [$backend, $options]) {
    $prec = $backend === 'auto' ? ['dtype' => DType::Float32, 'loss_scaler' => null] : Skein\train\training_precision($backend, $options);
    $params = new Parameters($dir);
    if ($prec['dtype'] !== DType::Float32) $params->master = DType::Float32;   // the weights and the optimizer in Float32, the model in the narrower dtype
    $model = load($dir, $prec['dtype'], weights: $params);
    $logits = $model->forward(count($text))->outputs['logits'];
    $loss = Skein\cross_entropy(Skein\slice($logits, [[0, count($text) - 1]]), new Input('targets', DType::Int64, [count($text) - 1]));
    $opt = new AdamW(1e-2, weightDecay: 1e-2);
    $opt->clipNorm = 1.0;
    $opt->lossScaler = $prec['loss_scaler'];
    $schedule = Schedule::warmupCosine(1e-2, 3, $steps, 0.1);
    $step = $opt->graph($loss, $params->inputs)->withBackend($backend, $options);
    $values = $params->values;
    $state = $opt->state($values);
    $t0 = microtime(true);
    $first = $last = 0.0;
    for ($k = 0; $k < $steps; $k++) {
        $opt->lr = $schedule->lr($k);
        $last = $opt->step($step, $values, $state, $k + 1, $data);
        if ($k === 0) $first = $last;
    }
    printf("%-60s %-8s loss %.3f -> %.3f in %.1f s%s\n", $name, $prec['dtype']->name, $first, $last, microtime(true) - $t0,
        $opt->lossScaler ? sprintf(' (loss scale %g, %d steps skipped)', $opt->lossScaler->scale, $opt->lossScaler->skipped) : '');
}
