<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Skein\{Cast, Graph, MatMul};

/**
 * The speed of products in Float32, Float16 and BFloat16 on a target: GFLOP/s of an n x n x n product, null where the target cannot run it or
 * gives a wrong result (more than 1% from the Float32 product). n grows from 512 until a Float32 product takes 2 ms or more (up to 2048: a GPU
 * is then measured on its arithmetic, not on the cost of a launch). A product's time is the difference of a run of five and a run of one
 * (what a run costs besides, uploading its input, cancels), the median of $reps of each after two to warm up; Float32's at the default matmul
 * precision, as training computes them (TF32 on ggml-cuda: a 3090's Float16 products are then no faster). Measured on a 3090: 512-cube products timed
 * with their upload ran about 1 TFLOP/s on a 3090 and Float16 1.4 times Float32 from the smaller upload alone, which CPU load moved
 * across 1.3 from run to run. Measured, so it holds for any device:
 * an older GPU without BFloat16 or with slow Float16 shows it here, not through its name.
 *
 * @param array $options the backend's options (['device' => 'ggml-cuda:0'])
 * @return array{Float32: ?float, Float16: ?float, BFloat16: ?float}
 */
function product_speeds(string $backend, array $options = [], int $reps = 7): array
{
    $p = new \Skein\Project(backend: $backend, options: $options);
    $median = function (array $v): float { sort($v); return $v[intdiv(count($v), 2)]; };
    /* ns of one product of n x n in $dt: the time of 1 + $k products less that of 1, over $k: [ns, the Float32 result of one product] (null:
     * the target cannot) */
    $time = function (int $n, \Buffers\DType $dt, int $k = 4) use ($p, $median, $reps): array {
        $v = [];
        for ($i = 0; $i < 2 * $n; $i++) $v[] = sin($i * 0.37) * 0.5;
        $row = pack('g*', ...$v);   /* (row i: the values from i on, so no PHP array of n * n numbers: 128 MB at 2048) */
        $bytes = '';
        for ($i = 0; $i < $n; $i++) $bytes .= substr($row, 4 * ($i % $n), 4 * $n);
        $a = \Buffers\Buffer::fromString($bytes)->view(\Buffers\DType::Float32, [$n, $n])->convert($dt);
        unset($bytes);
        $x = new \Skein\Input('a', $dt, [$n, $n]);
        $run = function (int $r) use ($x, $a, $p, $median, $reps): array {
            $y = null;
            for ($i = 0; $i < $r; $i++) {   /* (each product of its own operand: none is computed once for all) */
                $m = new MatMul($i ? $x + (float)$i / 64 : $x, $x);
                $y = $y === null ? $m : $y + $m;
            }
            $g = new Graph(['p' => new Cast($y, \Buffers\DType::Float32)]);
            $out = null;
            for ($k = 0; $k < 2; $k++) $out = $p->compute($g, ['a' => $a])[0];
            $t = [];
            for ($k = 0; $k < $reps; $k++) { $t0 = hrtime(true); $p->compute($g, ['a' => $a]); $t[] = hrtime(true) - $t0; }
            return [$median($t), $out];
        };
        [$t1, $out] = $run(1);
        [$tk] = $run(1 + $k);
        return [max(($tk - $t1) / $k, 1.0), $out];
    };
    $n = 512;
    $t = 2e6;
    try {
        while (($t = $time($n, \Buffers\DType::Float32)[0]) < 2e6 && $n < 2048) $n *= 2;
    } catch (\Throwable) {
    }
    /* products enough for 20 ms of difference: a run's own jitter (a busy host: milliseconds) stays small beside it (regression: with every
     * core busy a 3090's Float16 measured at a quarter of Float32's speed, from the 4 products of under a millisecond each) */
    $k = (int)min(32, max(4, ceil(2e7 / $t)));
    $want = null;
    $out = [];
    foreach (['Float32', 'Float16', 'BFloat16'] as $name) {
        try {
            [$ns, $r] = $time($n, constant(\Buffers\DType::class . "::$name"), $k);
            $host = $r->buffer->device->hostAccessible ? $r : $r->to(\Buffers\CpuDevice::get());
            $all = $host->buffer->toString();
            $vals = [];
            for ($i = 0, $step = max(1, intdiv($n * $n, 4093)); $i < $n * $n; $i += $step) $vals[] = unpack('g', $all, 4 * $i)[1];   /* (about 4096 of the values) */
            unset($all);
            if ($want === null) $want = $vals;
            $d = 0.0; $m = 0.0;
            foreach ($want as $i => $w) { $d = max($d, abs($vals[$i] - $w)); $m = max($m, abs($w)); }
            $out[$name] = $d <= 0.01 * $m ? 2.0 * $n ** 3 / $ns : null;   /* (FLOP per ns = GFLOP/s) */
            /* (test hook) SKEIN_PRECISION_NOISE=1: each speed scaled at random by 1/8 .. 8 (a measurement on a loaded host, exaggerated) */
            if ($out[$name] !== null && getenv('SKEIN_PRECISION_NOISE')) $out[$name] *= 8 ** (mt_rand(-1000, 1000) / 1000);
        } catch (\Throwable) {
            $out[$name] = null;
        }
    }
    return $out;
}

/**
 * The dtype to train in on a target, and the loss scaler it needs. Under prefer 'speed' (the default) half precision, unless the target's
 * Float32 products are faster by a wide margin, 2.5 times or more (a real hardware reason, a card without fast half precision such as Pascal's
 * Float16 at 1/64 rate, shows as a large factor, never a close one); within half precision BFloat16 (Float32's range, no loss scaler)
 * unless the device runs it far below full speed, under half of Float16's (a Vulkan device's BFloat16 at 1/16), else Float16 with dynamic
 * loss scaling (LossScaler). A first measurement near either line (Float32 1.6 to 2.5 times half precision, BFloat16 0.4 to 0.65 times
 * Float16) is measured again three times as long, and that decides by the same lines. (With every CPU core busy a 3090's measured
 * ratios move by a third, Float16 0.88 to 1.2 times Float32: lines at small factors would follow the load.) Under 'balance' and 'accuracy' the measurement does not decide: they train in Float32
 * (TF32-class products under 'balance', true Float32 under 'accuracy'), per their meanings. The master weights stay Float32 (Parameters):
 * load the model in the dtype returned (models\load($dir, $dtype, weights: $params)).
 *
 * The speeds are kept in the cache of the device profile (Tune::defaultFile(): $SKEIN_TUNE, else <cache dir>/tune.json, "precision") by the
 * device's identity (target, physical id, memory, driver series, a hash of the plugin) and Skein's version: a later run on the machine reuses
 * them and chooses the same, and the measuring is paid once; another device, driver or Skein build measures again. 'source' says which:
 * 'measured', 'measured longer' (a close first measurement, or one where a dtype failed: a dtype that fails once and runs once is not kept), 'cached', 'measured earlier in this process' (no cache, or no entry
 * for the device in it: the process's own first measurement, never a second one), 'given' ($speeds), or "prefer 'balance'" / "prefer 'accuracy'".
 *
 * @param ?array $speeds product_speeds()'s result (null: the cache's, else measured now); pass one to decide for a device that is not present
 * @param ?string $cache the cache file (null: Tune::defaultFile(); '' or $SKEIN_TUNE=none: none)
 * @return array{dtype: \Buffers\DType, loss_scaler: ?LossScaler, speeds: ?array, source: string, device: ?string}
 */
function training_precision(string $backend, array $options = [], ?array $speeds = null, ?string $cache = null, string $prefer = 'speed'): array
{
    if ($prefer !== 'speed') return ['dtype' => \Buffers\DType::Float32, 'loss_scaler' => null, 'speeds' => null, 'source' => "prefer '$prefer'", 'device' => null];
    static $decided = [];   /* (device identity => the speeds this process decided by) */
    $source = 'given';
    $id = null;
    if ($speeds === null) {
        $cache ??= \Skein\models\Tune::defaultFile() ?? '';
        $target = $backend . ':' . ($options['device'] ?? (array_values(array_filter(\Skein\devices(), fn($d) => $d['backend'] === $backend))[0]['name'] ?? ''));
        try {
            [$id] = \Skein\models\Tune::device($target);
            $id .= '|skein-' . phpversion('skein');
        } catch (\InvalidArgumentException) {
            $id = null;   /* (not a device of Skein\devices(): measured, not kept) */
        }
        $speeds = $cache !== '' && $id !== null ? (\Skein\models\Tune::read($cache)['precision'][$id]['speeds'] ?? null) : null;
        $source = 'cached';
        /* (widen round 9) a device this process measured already: that measurement, never a new one (without a cache, or with an entry gone,
         * a second measurement on a loaded host chose another dtype: a measured decision is the same on every run for one device and build) */
        if ($speeds === null && $id !== null && isset($decided[$id])) {
            $speeds = $decided[$id];
            $source = 'measured earlier in this process';
            if ($cache !== '') {
                try { \Skein\models\Tune::update($cache, function (array $d) use ($id, $target, $speeds) { $d['precision'][$id] ??= ['target' => $target, 'speeds' => $speeds]; return $d; }); }
                catch (\RuntimeException) {}
            }
        }
        if ($speeds === null) {
            $speeds = product_speeds($backend, $options);
            $source = 'measured';
            if (precision_choice($speeds)['close'] || in_array(null, $speeds, true)) {   /* (a dtype that failed: measured again, kept only if it fails again) */
                $again = product_speeds($backend, $options, 21);
                $failed = array_keys(array_filter($speeds, fn($v) => $v === null)) !== array_keys(array_filter($again, fn($v) => $v === null));
                $speeds = $again;
                $source = 'measured longer';
                if ($failed) {   /* (a dtype that ran once and failed once: not a property of the device; this run decides, the next measures again) */
                    trigger_error('training_precision(): ' . $target . "'s products failed in one of two measurements: the measurement is not kept", E_USER_WARNING);
                    $id = null;
                }
            }
            if ($cache !== '' && $id !== null) {
                try {   /* (another process's first measurement stays: one choice per machine) */
                    $kept = \Skein\models\Tune::update($cache, function (array $d) use ($id, $target, $speeds) {
                        $d['precision'][$id] ??= ['target' => $target, 'speeds' => $speeds];
                        return $d;
                    });
                    $speeds = $kept['precision'][$id]['speeds'] ?? $speeds;
                } catch (\RuntimeException $e) {
                    trigger_error("training_precision(): the measurement is not kept ({$e->getMessage()}): the next run measures again", E_USER_WARNING);
                }
            }
        }
    }
    if ($id !== null && $source !== 'given') $decided[$id] ??= $speeds;
    $dtype = precision_choice($speeds)['dtype'];
    return ['dtype' => $dtype, 'loss_scaler' => $dtype === \Buffers\DType::Float16 ? new LossScaler() : null, 'speeds' => $speeds, 'source' => $source, 'device' => $id];
}

/**
 * @internal training_precision()'s rule under prefer 'speed' on product_speeds(): the dtype, and whether the speeds are near one of its lines
 * (then measured longer)
 * @return array{dtype: \Buffers\DType, close: bool}
 */
function precision_choice(array $speeds): array
{
    [$f32, $f16, $bf] = [$speeds['Float32'] ?? null, $speeds['Float16'] ?? null, $speeds['BFloat16'] ?? null];
    $close = false;
    if ($bf !== null && $f16 !== null) {
        $r = $bf / $f16;
        $close = $r >= 0.4 && $r <= 0.65;
        $half = $r >= 0.5 ? [\Buffers\DType::BFloat16, $bf] : [\Buffers\DType::Float16, $f16];
    } elseif ($bf !== null || $f16 !== null) {
        $half = $bf !== null ? [\Buffers\DType::BFloat16, $bf] : [\Buffers\DType::Float16, $f16];
    } else {
        return ['dtype' => \Buffers\DType::Float32, 'close' => false];   /* (no half precision that computes right) */
    }
    if ($f32 === null) return ['dtype' => $half[0], 'close' => $close];
    $r = $f32 / $half[1];
    return ['dtype' => $r >= 2.5 ? \Buffers\DType::Float32 : $half[0], 'close' => $close || ($r >= 1.6 && $r < 2.5)];
}
