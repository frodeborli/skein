<?php
/**
 * Hardware acceptance test of libskein on a machine it has not run on (an AMD MI50 / MI60 rig, a V340, a DGX Spark, ...): one PASS/FAIL line per
 * check and a JSON summary at the end to paste back. Exit status 1 when a check failed.
 *
 *   php -d extension=buffers -d extension=skein tools/hardware-test.php [--json] [--skip-big] [--max-alloc-gb=8]
 *       [--smollm2=<dir with fp16/model.onnx and hf/tokenizer.json>] [--qwen08=<Qwen3.5-0.8B checkpoint dir>] [--skein-std=<bindings/php/skein-std>]
 *       [--tokens=50]
 *
 * SKEIN_PLUGIN_PATH names the plugins (libskein-backend-iree.so, and libskein-backend-onnxruntime.so for the ONNX Runtime comparisons and the
 * split with an NVIDIA card in the same machine). What it checks:
 *
 *  - every device of every backend (IREE: cpu, iree-cuda:N, iree-vulkan:N, iree-hip:N; ONNX Runtime: cpu, cuda:N), software rasterisers skipped:
 *    one graph per operation family (elementwise and transcendental, reductions, matmul Float32 / Float16 / one row, take and scatter_add, topk on a
 *    small axis and over a whole vocabulary of 248,320, pad / slice / concat, update_slice, casts, softmax-like chains, dynamic dimensions) equals
 *    the reference backend; an input is not written by the run; the largest tensor the device accepts; the transfer speed both ways;
 *  - the IREE compiler builds modules for the device's architecture (HIP: gfx906 is not a target this IREE knows; an MI50/MI60 runs through
 *    Vulkan, RADV, which gets IREE's generic Vulkan target; a HIP module needs the ROCm device libraries);
 *  - with --smollm2: greedy decoding of SmolLM2 (examples/llm/generate.php, 50 tokens) on every target, tok/s and the tokens against the
 *    reference backend's; with two or more GPUs (any backends): the model split over them by memory caps, tokens against the reference;
 *  - with --qwen08: Qwen3.5-0.8B through skein-std's Generator on every target that runs it, tok/s and tokens against the reference backend.
 */
use Buffers\{Buffer, CpuDevice, DType, Tensor};
use Skein\{Graph, Input};
use function Skein\{matmul, exp, tanh, sum, max, take, scatter_add, topk, concat, pad, cast, update_slice, reshape, slice};

if (!extension_loaded('skein')) { fwrite(STDERR, "the skein extension is not loaded\n"); exit(2); }
$opt = getopt('', ['json', 'max-alloc-gb::', 'skip-big', 'smollm2::', 'qwen08::', 'skein-std::', 'tokens::']);
$maxGb = (float)($opt['max-alloc-gb'] ?? 8);
$tokens = (int)($opt['tokens'] ?? 50);
$results = [];
$failed = false;
$speeds = [];

function check(string $name, bool $ok, string $note = ''): void
{
    global $results, $failed;
    $results[] = ['check' => $name, 'ok' => $ok, 'note' => $note];
    if (!$ok) $failed = true;
    echo $ok ? 'PASS ' : 'FAIL ', $name, $note === '' ? '' : " ($note)", "\n";
}
function f32(array $v, array $shape): Tensor { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
function i64(array $v, array $shape): Tensor { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape); }
function vals(Tensor $t): mixed { return json_decode(json_encode($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get())), true); }
function close(mixed $a, mixed $b, float $tol): bool
{
    if (is_array($a) || is_array($b)) { if (!is_array($a) || !is_array($b) || count($a) !== count($b)) return false; foreach ($a as $k => $v) if (!close($v, $b[$k], $tol)) return false; return true; }
    if ($a === null || $b === null) return $a === $b;
    if (is_nan((float)$a) || is_nan((float)$b)) return is_nan((float)$a) && is_nan((float)$b);
    if (is_infinite((float)$a) || is_infinite((float)$b)) return $a == $b;
    return abs($a - $b) <= $tol * \max(1.0, abs($a), abs($b));
}
/** the command line this script runs under, up to the script (the same php and -d options), for the subprocesses (Linux: /proc/self/cmdline; elsewhere ps) */
function php_cmd(): string
{
    $argv = explode("\0", rtrim((string)@file_get_contents('/proc/self/cmdline'), "\0"));
    if ($argv === ['']) $argv = preg_split('/\s+/', trim((string)@shell_exec('ps -o args= -p ' . getmypid())));   // (no /proc: macOS; paths without spaces)
    $out = [];
    foreach ($argv as $a) { if (str_ends_with($a, 'hardware-test.php')) break; $out[] = escapeshellarg($a); }
    return $out ? implode(' ', $out) : escapeshellarg(PHP_BINARY);
}

// ---- the machine ---------------------------------------------------------------------------------------
$backends = Skein\backends();
$info = function_exists('Skein\iree\info') ? Skein\iree\info() : null;
echo "php ", PHP_VERSION, ' on ', php_uname('m'), ' ', php_uname('r'), "; backends: ", implode(', ', array_map(fn($b, $d) => "$b (" . implode(' ', $d) . ')', array_keys($backends), $backends)), "\n";
if ($info) echo "IREE runtime {$info['runtime']}, compiler ", is_string($info['compiler'] ?? null) ? $info['compiler'] : json_encode($info['compiler'] ?? null), "\n";
$ireeDevs = $info ? array_values(array_filter(Skein\iree\devices(), fn($d) => !str_contains($d['label'], 'llvmpipe') && !str_contains(strtolower($d['label']), 'software'))) : [];
foreach ($ireeDevs as $d) printf("  %-16s %-8s %-34s %8.1f GB, largest allocation %s, %s\n", $d['name'], $d['arch'], $d['label'], $d['memory'] / 1e9, $d['max_allocation'] ? round($d['max_allocation'] / 1e9, 2) . ' GB' : 'unknown', $d['unified'] ? 'unified memory' : 'discrete');
if ($info) check('IREE compiler available', ($info['compiler'] ?? null) !== null && !str_contains((string)json_encode($info['compiler']), 'not'), is_string($info['compiler'] ?? null) ? $info['compiler'] : '');

/** the targets: [label, backend, options, device for inputs or null] */
$targets = [];
foreach ($ireeDevs as $d) $targets[] = [$d['name'] === 'cpu' ? 'iree-cpu' : $d['name'], 'iree', $d['name'] === 'cpu' ? [] : ['target' => $d['name']], $d['name'] === 'cpu' ? null : new Skein\iree\Device($d['name'])];
if (isset($backends['onnxruntime'])) {
    $targets[] = ['ort-cpu', 'onnxruntime', ['providers' => ['cpu']], null];
    foreach ($backends['onnxruntime'] as $dn) if (str_starts_with($dn, 'cuda:')) $targets[] = ["ort-$dn", 'onnxruntime', ['providers' => ['cuda', 'cpu']], null];
}

// ---- operation families per target --------------------------------------------------------------------------
$x = new Input('x', DType::Float32, [null, 8]);
$w = f32(array_map(fn($i) => (($i * 7) % 11 - 5) / 10, range(0, 63)), [8, 8]);
$table = f32(range(0, 39), [10, 4]);
$ids = new Input('ids', DType::Int64, [null]);
$u = new Input('u', DType::Float32, [null, 4]);
$h = tanh(matmul($x, $w)) + 0.5;
$row = new Input('r', DType::Float16, [1, 576]);
$wh = cast(f32(array_map(fn($i) => (($i * 13) % 17 - 8) / 64, range(0, 576 * 192 - 1)), [576, 192]), DType::Float16)->compute();
$voc = 248320;
$logits = f32(array_map(fn($i) => (($i * 7919) % 4001) / 64, range(0, $voc - 1)), [1, $voc]);
$lin = new Input('l', DType::Float32, [1, $voc]);
$sm = new Input('s', DType::Float32, [3, 66]);
$graphs = [
    'elementwise and transcendental' => [new Graph(['a' => exp($h * 0.1), 'b' => tanh($h) * 3 - 1]), ['x' => f32(range(0, 23), [3, 8])], 2e-3],
    'reductions' => [new Graph(['b' => sum($h, 1), 'c' => max($h)]), ['x' => f32(range(0, 23), [3, 8])], 2e-3],
    'matmul f32' => [new Graph(['y' => matmul($x, $w)]), ['x' => f32(range(0, 39), [5, 8])], 1e-4],
    'matmul f16, one row (a decode step)' => [new Graph(['y' => cast(matmul($row, $wh), DType::Float32)]), ['r' => cast(f32(array_map(fn($i) => sin($i) / 2, range(0, 575)), [1, 576]), DType::Float16)->compute()], 1e-2],
    'take and scatter_add' => [new Graph(['t' => take($table, $ids, 0), 's' => scatter_add($table, $ids, $u)]), ['ids' => i64([3, 1, 3], [3]), 'u' => f32(range(1, 12), [3, 4])], 1e-6],
    'topk' => [new Graph(['v' => topk($x, 3)[0], 'i' => topk($x, 3)[1]]), ['x' => f32([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], [2, 8])], 0],
    'topk over a vocabulary of 248,320 (k 1 and 8)' => [new Graph(['i1' => topk($lin, 1)[1], 'i8' => topk($lin, 8)[1], 'v8' => topk($lin, 8)[0]]), ['l' => $logits], 0],
    'pad, slice, concat' => [new Graph(['y' => slice(concat([pad($x, [[1, 0], [0, 2]]), pad($x, [[0, 1], [2, 0]])], 1), [[1, 3, 1]])]), ['x' => f32(range(0, 15), [2, 8])], 0],
    'update_slice' => [new Graph(['y' => update_slice($x, f32([100, 200], [1, 2]), [1, 3])]), ['x' => f32(range(0, 15), [2, 8])], 0],
    'casts Float16 and BFloat16' => [new Graph(['a' => cast(cast($x, DType::Float16), DType::Float32), 'b' => cast(cast($x, DType::BFloat16), DType::Float32)]), ['x' => f32(array_map(fn($i) => $i / 3, range(0, 15)), [2, 8])], 0],
    'softmax chain' => [new Graph(['p' => exp($sm - max($sm, 1, true)) / sum(exp($sm - max($sm, 1, true)), 1, true)]), ['s' => f32(array_map(fn($i) => sin($i), range(0, 197)), [3, 66])], 1e-5],
    'dynamic dimensions (3 rows, then 7)' => [new Graph(['y' => sum(tanh(matmul($x, $w)), 1)]), ['x' => f32(range(0, 55), [7, 8])], 1e-4],
];
foreach ($targets as [$label, $be, $bopts, $dev]) {
    foreach ($graphs as $name => [$g, $in, $tol]) {
        try {
            $ref = array_map('vals', $g->withBackend('reference')->compute($in));
            $gb = $g->withBackend($be, $bopts);
            if ($name === 'dynamic dimensions (3 rows, then 7)') $gb->compute($dev ? ['x' => f32(range(0, 23), [3, 8])->to($dev)] : ['x' => f32(range(0, 23), [3, 8])]);
            $got = array_map('vals', $gb->compute($dev ? array_map(fn($t) => $t->to($dev), $in) : $in));
            check("$label: $name", close($got, $ref, $tol));
        } catch (Throwable $e) { check("$label: $name", false, get_class($e) . ': ' . substr($e->getMessage(), 0, 200)); }
    }
    try {   // the run does not write its inputs (IREE updates the base of an update in place if it may)
        $xin = f32(range(0, 15), [2, 8]);
        if ($dev) $xin = $xin->to($dev);
        $graphs['update_slice'][0]->withBackend($be, $bopts)->compute(['x' => $xin]);
        check("$label: inputs unchanged by the run", vals($xin) === vals(f32(range(0, 15), [2, 8])));
    } catch (Throwable $e) { check("$label: inputs unchanged by the run", false, substr($e->getMessage(), 0, 200)); }
    if ($dev && !isset($opt['skip-big'])) {   // the largest tensor
        $best = 0;
        for ($gbs = 0.25; $gbs <= $maxGb; $gbs *= 2) {
            try { $big = (new Graph(['f' => Skein\full([(int)($gbs * 1e9)], 1, DType::Int8)]))->withBackend($be, $bopts)->compute([])[0]; $best = $gbs; unset($big); }
            catch (Throwable $e) { break; }
        }
        check("$label: largest tensor", $best > 0, $best ? "{$best} GB accepted" : 'not even 0.25 GB');
    }
    if ($dev) {
        $nb = 1 << 26;
        $host = Buffer::fromString(str_repeat("\x01", $nb))->view(DType::Int8, [$nb]);
        $host->to($dev);
        $s = hrtime(true); $d1 = $host->to($dev); $up = $nb / ((hrtime(true) - $s) / 1e9) / 1e9;
        $s = hrtime(true); $d1->to(CpuDevice::get()); $down = $nb / ((hrtime(true) - $s) / 1e9) / 1e9;
        check("$label: transfer", $up > 0 && $down > 0, sprintf('%.2f GB/s up, %.2f GB/s down', $up, $down));
    }
}

// ---- modules for each device's architecture (and the AMD targets) ----------------------------------------------
if ($info) {
    $probe = new Graph(['y' => sum(tanh(matmul($x, $w)), 1)]);
    $archs = [];
    foreach ($ireeDevs as $d) if ($d['kind'] !== 'cpu') $archs[$d['kind'] . ':' . $d['arch']] = true;
    foreach (['hip:gfx906', 'hip:gfx908', 'vulkan:gfx906'] as $t) $archs[$t] = true;
    foreach (array_keys($archs) as $t) {
        $path = tempnam(sys_get_temp_dir(), 'hwt') . '.mod';
        try { Skein\iree\compile($probe, $path, $t); check("compile for $t", filesize($path) > 0, filesize($path) . ' bytes'); }
        catch (Throwable $e) {
            $m = $e->getMessage();
            $known = str_starts_with($t, 'hip:') && (str_contains($m, 'Unknown ROCM target') || str_contains($m, 'ROCM bitcode'));
            check("compile for $t", $known, $known ? (str_contains($m, 'Unknown ROCM target')
                ? 'this IREE has no HIP target for ' . substr($t, 4) . ': an MI50/MI60 (gfx906) runs through Vulkan (RADV), see vulkan:gfx906'
                : 'the HIP target needs the ROCm device libraries (bitcode) on this machine: install ROCm, or pass flags => --iree-rocm-bc-dir=<dir>') : substr($m, 0, 200));
        }
        @unlink($path);
    }
}

// ---- SmolLM2 on every target, and split over the GPUs ---------------------------------------------------------
if (!empty($opt['smollm2'])) {
    $dir = rtrim($opt['smollm2'], '/');
    $gen = realpath(__DIR__ . '/../bindings/php/examples/llm/generate.php');
    $prompt = 'The capital of France is';
    $run = function (string $args) use ($gen, $dir, $prompt, $tokens) {
        $cmd = php_cmd() . ' ' . escapeshellarg($gen) . ' ' . escapeshellarg("$dir/fp16/model.onnx") . ' ' . escapeshellarg("$dir/hf/tokenizer.json") . ' ' . escapeshellarg($prompt) . " --tokens=$tokens --ids $args 2>&1";
        $out = shell_exec($cmd) ?? '';
        preg_match('/^\[[0-9,]*\]$/m', $out, $ids);
        preg_match('/then ([0-9.]+) tokens\/s/', $out, $rate);
        return [$ids[0] ?? null, (float)($rate[1] ?? 0), $out];
    };
    $runs = [];
    foreach ($ireeDevs as $d) $runs[$d['name'] === 'cpu' ? 'iree-cpu' : $d['name']] = $d['name'] === 'cpu' ? '--backend=iree' : "--backend=iree --target={$d['name']} --device={$d['name']}";
    if (isset($backends['onnxruntime'])) {
        $runs['ort-cpu'] = '--backend=onnxruntime';
        foreach ($backends['onnxruntime'] as $dn) if (str_starts_with($dn, 'cuda:')) $runs["ort-$dn"] = '--backend=onnxruntime --providers=cuda,cpu --device=cuda --graph';
    }
    [$first, , $out] = $run('--backend=reference');   // every target is compared with the reference backend
    if ($first === null) check('SmolLM2 on the reference backend', false, substr(trim(preg_replace('/\s+/', ' ', $out)), -240));
    foreach ($runs as $label => $args) {
        [$ids, $rate, $out] = $run($args);
        $speeds["smollm2 $label"] = $rate;
        if ($ids === null) { check("SmolLM2 on $label", false, substr(trim(preg_replace('/\s+/', ' ', $out)), -240)); continue; }
        check("SmolLM2 on $label", $ids === $first, sprintf('%.1f tokens/s%s', $rate, $ids === $first ? '' : ', tokens differ from the reference backend\'s'));
    }
    $gpus = [];
    foreach ($ireeDevs as $d) if ($d['kind'] !== 'cpu') $gpus["iree:{$d['name']}"] = (int)($d['memory'] / 2 ** 20);
    if (isset($backends['onnxruntime'])) foreach ($backends['onnxruntime'] as $dn) if (str_starts_with($dn, 'cuda:')) $gpus["onnxruntime:$dn"] = 0;
    if (count($gpus) >= 2 && $first !== null) {   // caps that force the weights (258 MB) over every GPU: each holds its runtime plus about a share
        $caps = [];
        foreach (array_keys($gpus) as $k) $caps[$k] = (str_starts_with($k, 'onnxruntime') ? 500 : 800) + intdiv(300, count($gpus)) . 'M';
        [$ids, $rate, $out] = $run('--devices=' . escapeshellarg(json_encode($caps)));
        $speeds['smollm2 split'] = $rate;
        check('SmolLM2 split over ' . implode(' + ', array_keys($caps)), $ids === $first, sprintf('%.1f tokens/s%s', $rate, $ids === null ? ': ' . substr(trim(preg_replace('/\s+/', ' ', $out)), -240) : ($ids === $first ? '' : ', tokens differ')));
    }
}

// ---- Qwen3.5-0.8B through skein-std --------------------------------------------------------------------------------
if (!empty($opt['qwen08'])) {
    $std = rtrim($opt['skein-std'] ?? (getenv('SKEIN_STD') ?: __DIR__ . '/../bindings/php/skein-std'), '/');
    if (!is_file("$std/vendor/autoload.php")) check('Qwen3.5-0.8B', false, "no $std/vendor/autoload.php (composer install in skein-std)");
    else {
        require_once "$std/vendor/autoload.php";
        $model = Skein\models\load($opt['qwen08'], DType::Float16);
        $tok = Skein\tokenizers\load($opt['qwen08']);
        $prompt = $tok->encode("<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n");
        $first = null;
        $qt = ['reference' => ['backend' => 'reference']];   // first: every target is compared with the reference backend
        foreach ($ireeDevs as $d) if ($d['kind'] !== 'cpu') $qt[$d['name']] = ['backend' => 'iree', 'target' => $d['name']];
        if (isset($backends['onnxruntime'])) foreach ($backends['onnxruntime'] as $dn) if (str_starts_with($dn, 'cuda:')) $qt["ort-$dn"] = ['backend' => 'onnxruntime', 'providers' => ['cuda', 'cpu'], 'cuda_graph' => true, 'sampleK' => 8];
        foreach ($qt as $label => $o) {
            try {
                $gen = new Skein\models\Generator($model, 256, $o);
                $ids = []; $times = [];
                foreach ($gen->generate($prompt, $tokens) as $id) { $ids[] = $id; $times[] = microtime(true); }
                $q = intdiv(count($times), 4);
                $rate = (count($times) - 1 - $q) / ($times[count($times) - 1] - $times[$q]);
                $speeds["qwen3.5-0.8b $label"] = round($rate, 1);
                if ($label === 'reference') { $first = $ids; unset($gen); continue; }
                check("Qwen3.5-0.8B on $label", $ids === $first, sprintf('%.1f tokens/s%s', $rate, $ids === $first ? '' : ', tokens differ from the reference backend\'s'));
                unset($gen);
            } catch (Throwable $e) { check("Qwen3.5-0.8B on $label", false, get_class($e) . ': ' . substr($e->getMessage(), 0, 240)); }
        }
    }
}

$summary = ['php' => PHP_VERSION, 'arch' => php_uname('m'), 'kernel' => php_uname('r'), 'backends' => $backends, 'iree' => $info, 'devices' => $ireeDevs, 'speeds' => $speeds, 'results' => $results, 'failed' => $failed];
if (isset($opt['json'])) echo json_encode($summary, JSON_PRETTY_PRINT), "\n";
else echo "\n", json_encode(['failed' => array_values(array_filter($results, fn($r) => !$r['ok'])), 'speeds' => $speeds, 'devices' => array_column($ireeDevs, 'name')]), "\n";
exit($failed ? 1 : 0);
