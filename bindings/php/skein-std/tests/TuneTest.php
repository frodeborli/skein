<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* CausalLM::autoTune(): the tuning cache (Skein\models\Tune) on the reference backend with the tiny Llama as a Q8_0 GGUF */

use Skein\models\Tune;

/** the tiny Llama exported as GGUF of $type (once per type) */
function tune_model(string $type = 'q8_0'): string
{
    static $files = [];
    if (!isset($files[$type])) {
        $files[$type] = sys_get_temp_dir() . "/skein-tune-tiny-$type-" . getmypid() . '.gguf';
        $dir = __DIR__ . '/data/llama-tiny';
        Skein\gguf\export(new Skein\safetensors\Weights($dir), $dir, $files[$type], $type);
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
    // the second run: its spot-check measures what the file holds (not the machine's timing, which a busy machine makes more than 15% off
    // three times: the device then rightly measured anew), so the entries are reused as they are
    foreach ($mine as $k => $_) $d['measurements'][$k] = 123.0;
    file_put_contents($f, json_encode($d));
    Tune::$measureWith = fn() => 123.0;
    try {
        $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
    } finally {
        Tune::$measureWith = null;
    }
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
    Tune::$measureWith = fn() => 50.0;   // (the device's products now take 50 us: 15% off by far, whatever the machine's load)
    try {
        $m->autoTune($f, ['reference:cpu'], [1, 2]);
    } finally {
        Tune::$measureWith = null;
    }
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

t('autoTune: the conclusions are a Generator\'s defaults per device (max_batch at B*, the numerics of a model whose numerics are auto); what the model\'s settings set wins; a model never tuned reads the default cache ($SKEIN_TUNE); greedy tokens at B=1 and B=2 are those of the untuned model', function () {
    $f = tune_file();
    $file = tune_model();
    $prompt = [1, 5, 9, 2];
    $run = function (Skein\models\CausalLM $m) use ($prompt): array {
        $g = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $one = iterator_to_array($g->generate($prompt, 6), false);
        [$two] = run_fibers([fn() => iterator_to_array($g->generate($prompt, 6), false), fn() => iterator_to_array($g->generate([1, 7], 6), false)]);
        return [$one, $two, $g->settings()];
    };
    $prev = getenv('SKEIN_TUNE');
    putenv('SKEIN_TUNE=none');
    /* (made-up measurements, as in the deterministic test below: the test is of where the defaults are read from, not of the timings. B* from real
     * timings moved on a busy machine (spot-check >15%), quick77: the second autoTune measured anew and the default cache held its B*) */
    Tune::$measureWith = fn($m, $n, $t, $b, $k) => 50.0;
    try {
        [$one0, $two0, $c0] = $run(Skein\models\load($file, project: P(), slots: 2));
        $m = Skein\models\load($file, project: P(), slots: 2);
        $r = $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
        [$one, $two, $c] = $run($m);
        check($one === $one0 && $two === $two0, 'tokens: ' . json_encode([$one0, $one, $two0, $two]));
        check(($c['stages'][0]['max_batch'] ?? null) === $r['reference:cpu']['max_batch'] && ($c['stages'][0]['numerics'] ?? null) === $r['reference:cpu']['kernel'], 'applied: ' . json_encode($c['stages'] ?? null));
        $m = Skein\models\load($file, project: P(), slots: 2, settings: ['maxBatch' => 3, 'stages' => ['0' => ['numerics' => 'exact']]]);
        $m->autoTune($f, ['reference:cpu'], [1, 2, 4]);
        $g = new Skein\models\Generator($m, 32, ['backend' => 'reference']);
        $g->generate($prompt, 2)->current();
        $c = $g->settings();
        check($c['max_batch'] === 3 && !isset($c['stages'][0]['max_batch']) && ($c['stages'][0]['numerics'] ?? null) === 'exact', 'the model\'s settings win: ' . json_encode($c));
        putenv("SKEIN_TUNE=$f");
        [, , $c] = $run(Skein\models\load($file, project: P(), slots: 2));
        check(($c['stages'][0]['max_batch'] ?? null) === $r['reference:cpu']['max_batch'], 'the default cache: ' . json_encode($c['stages'] ?? null));
    } finally {
        Tune::$measureWith = null;
        putenv($prev === false ? 'SKEIN_TUNE' : "SKEIN_TUNE=$prev");
    }
});

t('Tune::conclude on ggml-cuda measurements: the rows where the plugin\'s Q4_K product (the kernel exact of a q4_k weight) is at least 3% faster than ggml\'s best (MMVQ, MMQ) become q4k_mma_rows, the kernel is mixed, choices per product and B; none where it never wins (kernel llama.cpp)', function () {
    $id = 'dev';
    $products = ['q4_k|256|512' => [4, 'a'], 'q8_0|256|256' => [2, 'b']];
    $meas = [];
    $bs = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32];
    foreach ($bs as $b) {
        $meas[Tune::key($id, 'q4_k', 256, 512, $b, 'llama.cpp')] = 10.0 + 5 * $b;   // MMVQ grows with the rows; MMQ (2..8) flat at 40
        if ($b >= 2 && $b <= 8) $meas[Tune::key($id, 'q4_k', 256, 512, $b, 'mmq')] = 40.0;
        $meas[Tune::key($id, 'q4_k', 256, 512, $b, 'exact')] = $b <= 16 ? 20.0 : 300.0;   // the plugin's product: flat, then slower at 32
        $meas[Tune::key($id, 'q8_0', 256, 256, $b, 'llama.cpp')] = 8.0;
        if ($b >= 2 && $b <= 8) $meas[Tune::key($id, 'q8_0', 256, 256, $b, 'mmq')] = 30.0;
        $meas[Tune::key($id, 'q8_0', 256, 256, $b, 'exact')] = 50.0;
    }
    $c = Tune::conclude($products, $meas, $id, [1, 2, 4, 8, 16, 32], ['llama.cpp', 'exact']);
    check($c['kernel'] === 'mixed' && $c['q4k_mma_rows'] === '3:16', json_encode($c));   // (B=2: 20 against 20: not 3% faster)
    check($c['choices']['q4_k|256x512'] === [1 => 'mmvq', 2 => 'mmvq', 4 => 'marlin', 8 => 'marlin', 16 => 'marlin', 32 => 'mmq'] && $c['choices']['q8_0|256x256'][4] === 'mmvq', json_encode($c['choices']));
    check($c['step_us'][8] === 4 * 20.0 + 2 * 8.0, json_encode($c['step_us']));
    foreach ($bs as $b) $meas[Tune::key($id, 'q4_k', 256, 512, $b, 'exact')] = 500.0;
    $c = Tune::conclude($products, $meas, $id, [1, 2, 4, 8, 16, 32], ['llama.cpp', 'exact']);
    check($c['kernel'] === 'llama.cpp' && $c['q4k_mma_rows'] === 'none' && !isset($c['choices']), json_encode($c));
});

t('autoTune and deterministic (round 99, ggml-cuda): a deterministic Generator keeps the conclusions of its first batch when its model is tuned again; replay() of its recorded plan after the tune cache changed to other kernels runs the recorded ones (the same plan_info kernels and fingerprint) and gives the same tokens', function () {
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs ggml-cuda)\n"; return; }
    $file = tune_model();
    $prompt = [1, 5, 9, 2];
    // two sets of conclusions from made-up measurements: (A) ggml's MMQ faster from 2 rows (mmq_from q8_0:2), a pass as fast at 8 rows as at 1
    // (B* 8); (B) MMQ never faster (no mmq_from), every product 10 times as slow and a pass 8 times as slow at 8 rows (B* 1; slow enough that
    // autoTune's spot-check measures the device anew). The kernel 'llama.cpp' in both (the same graph)
    $tune = function (Skein\models\CausalLM $m, string $f, bool $a) {
        Tune::$measureWith = fn($m, $n, $t, $b, $k) => $k === 'mmq' ? ($a ? 5.0 : 5000.0) : ($k === 'exact' ? 40000.0 : ($a ? 50.0 : 500.0 * $b));
        try { return $m->autoTune($f, ['ggml:ggml-cuda:0'], [1, 2, 4, 8])['ggml:ggml-cuda:0']; } finally { Tune::$measureWith = null; }
    };
    $f = tune_file();
    $prev = getenv('SKEIN_TUNE');
    putenv("SKEIN_TUNE=$f");
    try {
        $a = $tune(Skein\models\load($file, project: P()), $f, true);
        $p = new Skein\Project(deterministic: true);
        $m = Skein\models\load($file, project: $p);
        $g = new Skein\models\Generator($m, 32, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
        $t1 = iterator_to_array($g->generate($prompt, 6), false);
        $s1 = $g->settings()['stages'] ?? null;
        $rec = $p->plan($g->graph());
        $k1 = array_map(fn($e) => $e['info']['kernels'] ?? null, $rec['plans']);
        check(($k1[0]['mmq_from']['q8_0'] ?? null) === 2, 'conclusion A in the recorded kernels: ' . json_encode($k1));
        // (a) the same model tuned again, to (B): the deterministic Generator keeps what it had at its first batch
        $b = $tune($m, $f, false);
        check($b['max_batch'] !== $a['max_batch'] && ($b['mmq_from'] ?? []) !== ($a['mmq_from'] ?? []) && ($s1['ggml-cuda:0']['max_batch'] ?? null) === $a['max_batch'], 'the two conclusions differ: ' . json_encode([$a, $b, $s1]));
        $t1b = iterator_to_array($g->generate($prompt, 6), false);
        check(($g->settings()['stages'] ?? null) === $s1 && $t1b === $t1 && $p->plan($g->graph())['fingerprint'] === $rec['fingerprint'], 'frozen: ' . json_encode([$s1, $g->settings()['stages'] ?? null, $t1, $t1b, $rec['fingerprint'], $p->plan($g->graph())['fingerprint']]));
        // (b) a new process's view: the cache now says (B); a Generator of a freshly loaded model replays the record: (A)'s kernels, the same tokens
        $q = new Skein\Project();
        $g2 = new Skein\models\Generator(Skein\models\load($file, project: $q), 32, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
        $q->replay($g2->graph(), $rec);
        $t2 = iterator_to_array($g2->generate($prompt, 6), false);
        $rec2 = $q->plan($g2->graph());
        check(array_map(fn($e) => $e['info']['kernels'] ?? null, $rec2['plans']) === $k1, 'replayed kernels: ' . json_encode([$k1, array_map(fn($e) => $e['info']['kernels'] ?? null, $rec2['plans'])]));
        check($rec2['fingerprint'] === $rec['fingerprint'] && $t2 === $t1, 'replayed: ' . json_encode([$rec['fingerprint'], $rec2['fingerprint'], $t1, $t2]));
        // without the record the new Generator takes (B): another plan
        $r = new Skein\Project(deterministic: true);
        $g3 = new Skein\models\Generator(Skein\models\load($file, project: $r), 32, ['backend' => 'ggml', 'device' => 'ggml-cuda:0']);
        iterator_to_array($g3->generate($prompt, 6), false);
        check($r->plan($g3->graph())['fingerprint'] !== $rec['fingerprint'], 'the cache\'s (B) gives another plan without the record');
    } finally {
        putenv($prev === false ? 'SKEIN_TUNE' : "SKEIN_TUNE=$prev");
    }
});
