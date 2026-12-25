<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute};

/**
 * The tuning cache of CausalLM::autoTune(): one JSON file shared by every model and process on the machine.
 *
 *   {"format": 1,
 *    "devices":      {"<device id>": {"target", "physical_id", "memory_bytes", "driver", "kernels"}},
 *    "measurements": {"<device id>|<op>|<type>|<K>x<N>|<B>|<kernel>": microseconds},
 *    "models":       {"<model key>": {"<device id>": {"kernel", "max_batch", "b_star", "mmq_from", "q4k_mma_rows", "step_us": {"<B>": us},
 *                                                     "choices": {"<type>|<K>x<N>": {"<B>": "mmvq" | "mmq" | "marlin" | "dense"}}}}}}
 *
 * A device id is its target ("ggml:ggml-cuda:0"), physical id, memory, driver series and a hash of the plugin that has its kernels: another card,
 * driver or Skein build is another device. A kernel is the numerics of a quantised product ('llama.cpp': integer products of a Q8_1 activation;
 * 'exact': the dequantised weight; on ggml-cuda a Q4_K weight's is the plugin's own product, marlin.cu, at prefer 'speed' it measures).
 * On ggml-cuda the conclusions choose per weight type, shape and B among ggml's MMVQ and MMQ and the plugin's Q4_K product (numerics 'mixed':
 * each product with the fastest kernel whatever its contract): "choices" per product, and the plan options that give them, mmq_from and
 * q4k_mma_rows. Writes take an exclusive lock (<file>.lock), read the file again under it, merge, and replace the file by a rename; a file of
 * a newer format is never written.
 */
final class Tune
{
    public const FORMAT = 1;
    public const BATCHES = [1, 2, 4, 8, 16, 32];
    /** null: measure() times the products; else measure() returns what this gives for the same arguments (tests: the cache's logic without the machine's timing) */
    public static ?\Closure $measureWith = null;

    /** the default cache: $SKEIN_TUNE (a file; "none": no default), else <cache dir>/tune.json (the cache dir of the device profile) */
    public static function defaultFile(): ?string
    {
        $f = getenv('SKEIN_TUNE');
        if ($f === 'none') return null;
        if ($f) return $f;
        $d = getenv('SKEIN_CACHE_DIR') ?: ((getenv('XDG_CACHE_HOME') ?: (getenv('HOME') ?: sys_get_temp_dir()) . '/.cache') . '/skein');
        return "$d/tune.json";
    }

    /**
     * (archs round 14) a checkpoint's key/value bound (Llama::kvBound), learned once per file: "kv_bounds": {"<key>": bound}. $key names the checkpoint (path, size, mtime,
     * configuration); a cached bound costs a read of the cache, not the dequantising of every layer's key and value projections (24 s for an 8B GGUF).
     * No cache ($SKEIN_TUNE=none): computed each time
     */
    public static function kvBound(string $key, callable $compute): ?float
    {
        $file = self::defaultFile();
        if ($file !== null) {
            $d = self::read($file);
            if (isset($d['kv_bounds'][$key])) return (float)$d['kv_bounds'][$key];
        }
        $b = $compute();
        if ($b !== null && $file !== null && is_finite($b)) {
            try { self::update($file, function (array $d) use ($key, $b) { $d['kv_bounds'][$key] = $b; return $d; }); } catch (\Throwable) { /* (a cache that cannot be written: the bound is still right) */ }
        }
        return $b;
    }

    public static function read(string $file): array
    {
        $d = is_file($file) ? json_decode((string)file_get_contents($file), true) : null;
        return is_array($d) ? $d : ['format' => self::FORMAT, 'devices' => [], 'measurements' => [], 'models' => []];
    }

    /** the device's id and what identifies it (target: "backend:name") */
    public static function device(string $target): array
    {
        [$be, $name] = explode(':', $target, 2) + [1 => ''];
        $info = null;
        foreach (\Skein\devices() as $d) if ($d['backend'] === $be && $d['name'] === $name) $info = $d;
        if (!$info) throw new \InvalidArgumentException("autoTune(): no device '$target' (Skein\\devices())");
        $driver = '';
        if (str_contains($name, 'cuda') && is_readable('/proc/driver/nvidia/version') && preg_match('/Kernel Module\D*(\d+)\./', (string)file_get_contents('/proc/driver/nvidia/version'), $m)) $driver = "nvidia-$m[1]";
        $kernels = 'builtin';
        foreach (explode(':', (string)getenv('SKEIN_PLUGIN_PATH')) as $p) if ($p !== '' && str_contains(basename($p), "backend-$be") && is_file($p)) $kernels = substr(md5_file($p), 0, 12);
        $d = ['target' => $target, 'physical_id' => $info['physical_id'], 'memory_bytes' => $info['memory_bytes'], 'driver' => $driver, 'kernels' => $kernels];
        return [substr(md5(json_encode($d)), 0, 16), $d];
    }

    /** the model's quantised (and plain) products: "type|K|N" => [count, a weight of that shape] */
    public static function products(CausalLM $m): array
    {
        $w = $m->weights;
        $out = [];
        foreach ($w->names() as $n) {
            $s = $w->shape($n);
            if (count($s) !== 2 || !str_ends_with($n, '.weight') || min($s) < 16 || str_contains($n, 'embed_tokens') && $w->has('lm_head.weight')) continue;   // (an embedding is a gather, unless it is the tied head too)
            $type = $w->quantFormat($n) ?? $w->layout($n) ?? strtolower($w->dtype($n)->name);
            $key = "$type|$s[1]|$s[0]";
            $out[$key] = [($out[$key][0] ?? 0) + 1, $out[$key][1] ?? $n];
        }
        return $out;
    }

    /** microseconds of one product of B rows by the weight $name on $target with $kernel (the difference of 9 and 1 products in one run, by 8: a run's own cost cancels) */
    public static function measure(CausalLM $m, string $name, string $target, int $b, string $kernel): float
    {
        if (self::$measureWith) return (self::$measureWith)($m, $name, $target, $b, $kernel);
        [$be, $dev] = explode(':', $target, 2) + [1 => ''];
        $w = $m->weights;
        $wq = $w->quantFormat($name) || $w->layout($name) ? new Cast($w->quantized($name), DType::Float32) : new Cast($w->get($name), DType::Float32);
        $k = $w->shape($name)[1];
        $wt = new Permute($wq, [1, 0]);
        $time = function (int $r) use ($be, $dev, $b, $k, $wt, $kernel, $w, $name): float {
            $x = new Input('x', DType::Float32, [$b, $k]);
            $y = null;
            for ($i = 0; $i < $r; $i++) {   // (one input: what the runs upload does not grow with r; each product its own activation, on the device)
                $xi = $i ? $x + (float)$i / 64 : $x;
                $a = $w->quantFormat($name) ? new Cast(new Cast($xi, 'q8_1'), DType::Float32) : $xi;   // (libskein removes it under the kernel 'exact', the numerics)
                $p = new MatMul($a, $wt);
                $y = $y === null ? $p : $y + $p;
            }
            $xs = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($j) => sin($j * 0.01), range(0, $b * $k - 1))))->view(DType::Float32, [$b, $k])];
            $o = $be === 'reference' ? [] : ['device' => $dev] + ($kernel === 'mmq' ? ['mmq_from' => self::ggmlType((string)$w->quantFormat($name)) . ':1'] : []);
            $g = new Graph(['y' => $y]);
            $p = new \Skein\Project(backend: $be, options: $o, numerics: $kernel === 'mmq' ? 'llama.cpp' : $kernel, prefer: 'speed', batching: 'off');
            for ($i = 0; $i < 2; $i++) $p->compute($g, $xs);   // (compiled, weights on the device)
            $best = INF;
            for ($rep = 0; $rep < 3; $rep++) {
                $n = 0;
                $t0 = hrtime(true);
                do { $p->compute($g, $xs); $n++; } while (hrtime(true) - $t0 < 20e6 && $n < 200);
                $best = min($best, (hrtime(true) - $t0) / 1e3 / $n);
            }
            return $best;
        };
        return max(0.01, ($time(9) - $time(1)) / 8);
    }

    /** ggml's name of a block-quantised format ('q4_k' -> 'q4_K') */
    public static function ggmlType(string $format): string
    {
        return preg_replace('/_k$/', '_K', $format);
    }

    /**
     * the model's conclusions on a device from the measurements: per type the batch from which ggml-cuda's MMQ beats its MMVQ (mmq_from: up to 8
     * rows, where ggml takes MMVQ; measured as the kernel 'mmq'), the rows for which the plugin's own Q4_K product beats both (q4k_mma_rows: its
     * time is the kernel 'exact' of a q4_k weight on ggml-cuda; at least 3% faster, as a product of its own splits the step's graph), per kernel
     * (numerics; 'mixed': each product's fastest) the step's products at each B, the faster kernel at B=1 ('mixed' where it is never slower than
     * 'llama.cpp' and has a product of its own), B*, and per product and B the kernel chosen
     */
    public static function conclude(array $products, array $meas, string $id, array $batches, array $kernels): ?array
    {
        $mmqFrom = [];
        foreach ($products as $key => [$count]) {   // per type: the least B from which MMQ is faster at every measured B up to 8, for the bulk of its weights
            [$type, $k, $n] = explode('|', $key);
            $from = null;
            for ($b = 8; $b >= 2; $b--) {
                $q = $meas[self::key($id, $type, (int)$k, (int)$n, $b, 'mmq')] ?? null;
                $v = $meas[self::key($id, $type, (int)$k, (int)$n, $b, 'llama.cpp')] ?? null;
                if ($q === null || $v === null) continue;
                if ($q >= $v) break;
                $from = $b;
            }
            $mmqFrom[$type][] = [$count * $k * $n, $from];
        }
        foreach ($mmqFrom as $type => $v) {   // (the shape with the most weight bytes decides)
            usort($v, fn($a, $b) => $b[0] <=> $a[0]);
            if ($v[0][1] === null) unset($mmqFrom[$type]); else $mmqFrom[$type] = $v[0][1];
        }
        /* q4_k on ggml-cuda (the kernel 'mmq' measured): the plugin's product per B against ggml's best; the window of B where it wins, for the shape
         * with the most weight bytes */
        $ggml = function (string $type, int $k, int $n, int $b) use ($meas, $id): ?float {
            $v = $meas[self::key($id, $type, $k, $n, $b, 'llama.cpp')] ?? null;
            $q = $b >= 2 && $b <= 8 ? $meas[self::key($id, $type, $k, $n, $b, 'mmq')] ?? null : null;
            return $v === null ? null : ($q !== null && $q < $v ? $q : $v);
        };
        $window = null;
        $best = 0;
        foreach ($products as $key => [$count]) {
            [$type, $k, $n] = explode('|', $key);
            if ($type !== 'q4_k' || $count * $k * $n <= $best || !isset($meas[self::key($id, $type, (int)$k, (int)$n, 2, 'mmq')])) continue;
            $best = $count * $k * $n;
            $bs = [];
            foreach ($meas as $mk => $_) if (preg_match('/^' . preg_quote("$id|matmul|$type|{$k}x$n|", '/') . '(\d+)\|exact$/', $mk, $m)) $bs[] = (int)$m[1];
            sort($bs);
            $from = $to = null;
            foreach ($bs as $b) {
                $g = $ggml($type, (int)$k, (int)$n, $b);
                $wins = $g !== null && $meas[self::key($id, $type, (int)$k, (int)$n, $b, 'exact')] < 0.97 * $g;
                if ($wins && $from === null) $from = $b;
                if ($wins) $to = $b;
                if (!$wins && $from !== null) break;
            }
            $window = $from === null ? 'none' : "$from:$to";
        }
        if ($window !== null) $kernels = [...$kernels, 'mixed'];
        $inWindow = fn(int $b) => $window !== null && $window !== 'none' && $b >= (int)explode(':', $window)[0] && $b <= (int)explode(':', $window)[1];
        $choices = [];
        $step = [];
        foreach ($kernels as $kn) foreach ($batches as $b) {
            $t = 0.0;
            foreach ($products as $key => [$count]) {
                [$type, $k, $n] = explode('|', $key);
                $marlin = $kn === 'mixed' && $type === 'q4_k' && $inWindow($b);
                $v = $meas[self::key($id, $type, (int)$k, (int)$n, $b, $marlin ? 'exact' : self::kernelOf($type, $kn === 'mixed' ? 'llama.cpp' : $kn))] ?? null;
                if ($v === null) continue 3;
                $mmq = $kn !== 'exact' && !$marlin && isset($mmqFrom[$type]) && $b >= $mmqFrom[$type] && $b <= 8;
                if ($mmq) $v = $meas[self::key($id, $type, (int)$k, (int)$n, $b, 'mmq')];
                if ($kn === 'mixed') $choices["$type|{$k}x$n"][$b] = $marlin ? 'marlin' : (self::kernelOf($type, 'llama.cpp') === 'exact' ? 'dense' : ($mmq || $b > 8 ? 'mmq' : 'mmvq'));
                $t += $count * $v;
            }
            $step[$kn][$b] = $t;
        }
        if (!$step) return null;
        $mixed = $step['mixed'] ?? null;
        unset($step['mixed']);
        uasort($step, fn($x, $y) => reset($x) <=> reset($y));
        $kernel = array_key_first($step);
        if ($mixed && $window !== 'none' && $kernel === 'llama.cpp' && !array_filter($mixed, fn($t, $b) => $t > $step['llama.cpp'][$b], ARRAY_FILTER_USE_BOTH)) {
            $kernel = 'mixed';
            $step['mixed'] = $mixed;
        }
        $s = $step[$kernel];
        $bs = array_keys($s);
        $bStar = end($bs);
        foreach ($bs as $i => $b) {   // B*: from here on more rows a pass give less than 15% more tokens a second (the products have become compute-bound)
            if (!isset($bs[$i + 1])) break;
            $nb = $bs[$i + 1];
            if (($nb / $s[$nb]) / ($b / $s[$b]) < 1.15) { $bStar = $b; break; }
        }
        return ['kernel' => $kernel, 'max_batch' => $bStar, 'b_star' => $bStar, 'mmq_from' => $kernel === 'llama.cpp' || $kernel === 'mixed' ? $mmqFrom : []]
            + ($window !== null ? ['q4k_mma_rows' => $kernel === 'mixed' ? $window : 'none'] : [])
            + ['step_us' => array_map(fn($v) => round($v, 1), $s)] + ($kernel === 'mixed' ? ['choices' => $choices] : []);
    }

    public static function key(string $id, string $type, int $k, int $n, int $b, string $kernel): string
    {
        return "$id|matmul|$type|{$k}x$n|$b|$kernel";
    }

    /** a plain (not block-quantised) weight has one kernel: its numerics do not change its product */
    public static function kernelOf(string $type, string $kernel): string
    {
        return in_array($type, ['q8_0', 'q4_k', 'q5_k', 'q6_k'], true) ? $kernel : 'exact';
    }

    /** runs $fn(array $data): ?array under the cache's lock with the file as it is now; writes what it returns (null: nothing) unless the file is newer */
    public static function update(string $file, callable $fn): array
    {
        $dir = dirname($file);
        if (!is_dir($dir)) @mkdir($dir, 0777, true);
        $lock = fopen("$file.lock", 'c');
        if (!$lock || !flock($lock, LOCK_EX)) throw new \RuntimeException("autoTune(): cannot lock $file.lock");
        try {
            $data = self::read($file);
            $newer = ($data['format'] ?? 0) > self::FORMAT;
            $out = $fn($newer ? ['format' => self::FORMAT, 'devices' => [], 'measurements' => [], 'models' => []] : $data);
            if ($out !== null && !$newer) {
                $tmp = "$file.tmp." . getmypid();
                if (file_put_contents($tmp, json_encode($out, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES) . "\n") === false || !rename($tmp, $file)) {
                    @unlink($tmp);
                    throw new \RuntimeException("autoTune(): cannot write $file");
                }
            }
            return $out ?? $data;
        } finally {
            flock($lock, LOCK_UN);
            fclose($lock);
        }
    }
}
