<?php
/* CausalLM::autoTune(): the tuning cache (Skein\models\Tune) on the reference backend with the tiny Llama as a Q8_0 GGUF */

use Skein\models\Tune;

/** the tiny Llama exported as GGUF of $type (once per type) */
function tune_model(string $type = 'q8_0'): string
{
    static $files = [];
    if (!isset($files[$type])) {
        $files[$type] = sys_get_temp_dir() . "/skein-tune-tiny-$type-" . getmypid() . '.gguf';
        $dir = __DIR__ . '/data/llama-tiny';
        Skein\gguf\export($files[$type], new Skein\safetensors\Weights($dir), $dir, $type);
        register_shutdown_function(fn() => @unlink($files[$type]));
    }
    return $files[$type];
}

function tune_file(): string
{
    $f = sys_get_temp_dir() . '/skein-tune-' . getmypid() . '-' . bin2hex(random_bytes(4)) . '.json';
    register_shutdown_function(fn() => array_map('unlink', glob("$f*")));
    return $f;
}

t('autoTune: measurements per device, op, type, shape, B and kernel; per model the faster kernel and B*; a device of another machine already in the file is kept (merged); a second run reuses the entries (one spot-check)', function () {
    $f = tune_file();
    $other = ['format' => 1, 'devices' => ['feedfeedfeedfeed' => ['target' => 'ggml:ggml-cuda:0', 'physical_id' => 'x', 'memory_bytes' => 1, 'driver' => 'nvidia-1', 'kernels' => 'k']],
        'measurements' => ['feedfeedfeedfeed|matmul|q8_0|64x64|1|llama.cpp' => 5.0], 'models' => ['m' => ['feedfeedfeedfeed' => ['kernel' => 'exact', 'max_batch' => 4]]]];
    file_put_contents($f, json_encode($other));
    $m = Skein\models\load(tune_model());
    $r = $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
    check(array_keys($r) === ['reference:cpu'] && in_array($r['reference:cpu']['kernel'], ['llama.cpp', 'exact'], true) && in_array($r['reference:cpu']['max_batch'], [1, 2, 4], true), json_encode($r));
    $d = Tune::read($f);
    [$id] = Tune::device('reference:cpu');
    check(isset($d['devices'][$id], $d['devices']['feedfeedfeedfeed'], $d['measurements']['feedfeedfeedfeed|matmul|q8_0|64x64|1|llama.cpp'], $d['models']['m']), 'the other device is kept');
    $mine = array_filter($d['measurements'], fn($k) => str_starts_with($k, "$id|matmul|q8_0|"), ARRAY_FILTER_USE_KEY);
    check(isset($d['measurements']["$id|matmul|q8_0|64x64|2|llama.cpp"], $d['measurements']["$id|matmul|q8_0|64x64|2|exact"]) && count($mine) === count(Tune::products($m)) * 3 * 2, 'keys: ' . json_encode(array_keys($mine)));
    $models = array_values(array_filter(array_keys($d['models']), fn($k) => $k !== 'm'));
    check(count($models) === 1 && isset($d['models'][$models[0]][$id]['step_us'][4]), 'the model\'s conclusions');
    $t0 = hrtime(true);
    $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
    check(Tune::read($f)['measurements'] == $d['measurements'], 'reused');
});

t('autoTune: a device more than 15% off at its spot-check is measured anew (stale entries); a file of a newer format is read but never written', function () {
    $f = tune_file();
    $m = Skein\models\load(tune_model());
    $m->autoTune($f, ['reference:cpu'], [1, 2]);
    $d = Tune::read($f);
    [$id] = Tune::device('reference:cpu');
    foreach ($d['measurements'] as $k => &$v) $v = 1e6;   // as if the device had been 10^4 times slower
    unset($v);
    file_put_contents($f, json_encode($d));
    $m->autoTune($f, ['reference:cpu'], [1, 2]);
    $after = Tune::read($f)['measurements'];
    check(count($after) === count($d['measurements']) && max($after) < 1e6, 'measured anew: ' . json_encode(array_slice($after, 0, 2)));
    file_put_contents($f, json_encode(['format' => 99, 'whatever' => true]));
    $r = $m->autoTune($f, ['reference:cpu'], [1, 2]);
    check(isset($r['reference:cpu']) && json_decode(file_get_contents($f), true) === ['format' => 99, 'whatever' => true], 'a newer format is left alone');
});

t('autoTune: two processes tuning two models into one file at once: both models and every measurement are in it (a lock, the file read again under it, a rename)', function () {
    $f = tune_file();
    $args = [];
    $cmd = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
        : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (no /proc: macOS; paths without spaces)
    for ($i = 1; $i < count($cmd) && !str_ends_with($cmd[$i], '.php'); $i++) $args[] = $cmd[$i];
    $code = 'require ' . var_export(dirname(__DIR__) . '/vendor/autoload.php', true) . '; Skein\models\load($argv[1])->autoTune($argv[2], ["reference:cpu"], [1, 2, 4]); echo "done\n";';
    $ps = [];
    foreach ([tune_model('q8_0'), tune_model('f32')] as $k => $model) {
        $ps[$k] = proc_open([PHP_BINARY, ...$args, '-r', $code, $model, $f], [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes[$k]);
    }
    $out = [];
    foreach ($ps as $k => $p) { $out[$k] = stream_get_contents($pipes[$k][1]) . stream_get_contents($pipes[$k][2]); proc_close($p); }
    check($out === ["done\n", "done\n"], json_encode($out));
    $d = Tune::read($f);
    [$id] = Tune::device('reference:cpu');
    check(count($d['models']) === 2 && isset($d['measurements']["$id|matmul|q8_0|64x64|4|exact"], $d['measurements']["$id|matmul|float32|64x64|4|exact"]), json_encode(array_keys($d['models'])));
});

t('autoTune: the conclusions are a Generator\'s defaults per device (max_batch at B*, the numerics of a model whose numerics are auto); what config() sets wins; a model never tuned reads the default cache ($SKEIN_TUNE); greedy tokens at B=1 and B=2 are those of the untuned model', function () {
    $f = tune_file();
    $file = tune_model();
    $prompt = [1, 5, 9, 2];
    $run = function (Skein\models\CausalLM $m) use ($prompt): array {
        $m->config(['slots' => 2]);
        $g = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $one = iterator_to_array($g->generate($prompt, 6), false);
        [$two] = run_fibers([fn() => iterator_to_array($g->generate($prompt, 6), false), fn() => iterator_to_array($g->generate([1, 7], 6), false)]);
        return [$one, $two, $g->config()];
    };
    $prev = getenv('SKEIN_TUNE');
    putenv('SKEIN_TUNE=none');
    try {
        [$one0, $two0, $c0] = $run(Skein\models\load($file));
        $m = Skein\models\load($file);
        $r = $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
        [$one, $two, $c] = $run($m);
        check($one === $one0 && $two === $two0, 'tokens: ' . json_encode([$one0, $one, $two0, $two]));
        check(($c['stages'][0]['max_batch'] ?? null) === $r['reference:cpu']['max_batch'] && ($c['stages'][0]['numerics'] ?? null) === $r['reference:cpu']['kernel'], 'applied: ' . json_encode($c['stages'] ?? null));
        $m->config(['max_batch' => 3, 'stages' => ['0' => ['numerics' => 'exact']]]);
        $g = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $g->generate($prompt, 2)->current();
        $c = $g->config();
        check(($c['stages'][0]['max_batch'] ?? null) === 3 && ($c['stages'][0]['numerics'] ?? null) === 'exact', 'config() wins: ' . json_encode($c['stages'] ?? null));
        putenv("SKEIN_TUNE=$f");
        [, , $c] = $run(Skein\models\load($file));
        check(($c['stages'][0]['max_batch'] ?? null) === $r['reference:cpu']['max_batch'], 'the default cache: ' . json_encode($c['stages'] ?? null));
    } finally {
        putenv($prev === false ? 'SKEIN_TUNE' : "SKEIN_TUNE=$prev");
    }
});
