<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The scenario gate's shared parts (tools/scenario-gate.sh runs them; see its header). A scenario is a few realistic end-to-end runs in one
 * process; each asserts, in one pass, values against the reference, the number of compiles, the card's memory after freeing, no weight moves
 * in steady steps, bit-identical results from one seed, and the time of a steady step against a recorded baseline.
 *
 * The child process prints marker lines that scenarios/run.php (the parent, which runs the child in a pseudo terminal so libskein prints its
 * hints) reads:  @@OK name | @@FAIL name: why | @@PHASE name maxCompiles | @@TIME name seconds
 */
require_once __DIR__ . '/../bootstrap.php';
echo "@@DEVICE " . sc_device() . "\n";
use Buffers\{Buffer, DType, Tensor};

const SC_DIR = __DIR__ . '/..';
const SC_ROOT = __DIR__ . '/../../../../..';

/** the device the scenarios run on: SC_DEVICE, else the first ggml device that is not host memory (the card), else ggml-cpu:0 */
function sc_device(): string
{
    if ($d = getenv('SC_DEVICE')) return $d;
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')) return $d;
    return 'ggml-cpu:0';
}

function sc_on_card(): bool { return !str_starts_with(sc_device(), 'ggml-cpu'); }

/** a project of the scenarios: on one device (or, with $devices, as given), at the tests' prefer 'accuracy' */
function sc_project(array $args = []): Skein\Project
{
    return new Skein\Project(...($args + ['prefer' => 'accuracy', 'backend' => 'ggml', 'options' => ['device' => sc_device()]]));
}

/**
 * The bytes the card has free now, read from the driver: nvidia-smi where it works, else CUDA's cuMemGetInfo through python (black's nvidia-smi is broken
 * by an NVML mismatch). The device list's own free_memory is read once, at start: it does not move. The whole card: nothing else of ours runs on it
 * during a scenario (the 3090 under runs/gpu.lock, black under run-guarded.sh); the slack of sc_freed() covers the rest.
 */
function sc_free(?string $dev = null): int
{
    $dev ??= sc_device();
    $i = preg_match('/:(\d+)$/', $dev, $m) ? (int)$m[1] : 0;
    $smi = trim((string)@shell_exec("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $i 2>/dev/null"));
    if (is_numeric($smi)) return (int)$smi << 20;
    $py = 'import ctypes;c=ctypes.CDLL("libcuda.so.1");c.cuInit(0);d=ctypes.c_int();c.cuDeviceGet(ctypes.byref(d),' . $i . ');x=ctypes.c_void_p();c.cuCtxCreate_v2(ctypes.byref(x),0,d);'
        . 'f=ctypes.c_size_t();t=ctypes.c_size_t();c.cuMemGetInfo_v2(ctypes.byref(f),ctypes.byref(t));print(f.value)';
    $out = trim((string)@shell_exec('python3 -c ' . escapeshellarg($py) . ' 2>/dev/null'));
    if (!is_numeric($out)) throw new RuntimeException("the card's free memory cannot be read (nvidia-smi and python3 with CUDA both failed)");
    return (int)$out;
}

function sc_mib(int $b): string { return sprintf('%.1f MiB', $b / 1048576); }

/** a phase ends: libskein's compiles since the last phase are at most $max (the parent counts the hint lines) */
function sc_phase(string $name, int $max): void
{
    echo "@@PHASE $name $max\n";
}

/** run $fn, which returns [name => seconds] of its steady steps if it has them */
function sc(string $name, callable $fn): void
{
    $filter = $GLOBALS['argv'][1] ?? '';
    if ($filter !== '' && !str_contains($name, $filter)) return;
    try {
        $times = $fn();
        foreach ((array)$times as $k => $s) echo "@@TIME $name/$k ", sprintf('%.6f', $s), "\n";
        echo "@@OK $name\n";
    } catch (Throwable $e) {
        echo "@@FAIL $name: ", get_class($e), ': ', str_replace("\n", ' / ', $e->getMessage()), ' at ', basename($e->getFile()), ':', $e->getLine(), "\n";
    }
    gc_collect_cycles();
}

/** the median of the steady steps' seconds */
function sc_median(array $s): float
{
    sort($s);
    return $s[intdiv(count($s), 2)];
}

/** the tensors of a model or trainer that are in host memory (on a card: none should be, in steady state) */
function sc_host_values(array $ts): array
{
    return array_keys(array_filter($ts, fn($v) => $v instanceof Tensor && $v->buffer->device->hostAccessible && !Skein\resident($v)));
}

/**
 * The card's memory after a workload that makes and frees everything it holds: one run warms the device (its context, pools, kernels: kept for
 * the next), then two more are measured; the card's free memory after each is back to the warm figure within a slack derived from the run
 * itself: the larger of 10% of what the workload held at its peak and 64 MiB (the pools and the driver round to MiB; a leaked plan holds the
 * model's weights, more than the peak's tenth). $work($k) makes what it needs (a graph of its own each cycle: a plan found again by its structure would hide a leak of the first), calls sc_peak() when it holds most,
 * and holds nothing after it returns. Not asserted on the CPU (host memory is the process's heap, not a device's).
 */
function sc_freed(callable $work, string $what): void
{
    if (!sc_on_card()) return;
    $GLOBALS['sc_peak'] = 0;
    $work(0); gc_collect_cycles();
    $warm = sc_free();
    $slack = max(64 << 20, (int)(0.10 * $GLOBALS['sc_peak']));
    foreach ([1, 2] as $k) {
        $work($k); gc_collect_cycles();
        $lost = $warm - sc_free();
        check($lost <= $slack, "$what: after run " . ($k + 1) . " the card holds " . sc_mib($lost) . ' more than after the first (slack ' . sc_mib($slack) . ', the workload held ' . sc_mib($GLOBALS['sc_peak']) . ' at its peak)');
    }
}

/** inside a sc_freed() workload: note how much the card has lost since $before (taken at the start) */
function sc_peak(int $before): void
{
    $GLOBALS['sc_peak'] = max($GLOBALS['sc_peak'] ?? 0, $before - sc_free());
}

/** the plan of a graph with the most copies in its last run: [run_input_copies, run_result_reads] (the ggml backend's plan_info) */
function sc_copies(Skein\Project $p, Skein\Graph $g): array
{
    $in = $out = 0;
    foreach ($p->stats($g)['plans'] ?? [] as $pl) {
        $bi = $pl['backend_info'] ?? [];
        $in = max($in, (int)($bi['run_input_copies'] ?? 0));
        $out = max($out, (int)($bi['run_result_reads'] ?? 0));
    }
    return [$in, $out];
}

/**
 * A synthetic Llama checkpoint of realistic proportions in a directory of its own (the real models are not on every machine): $vocab x $hidden
 * tied embedding, $layers layers, Float32, weights from a seeded block (repeated at other offsets): ~480 MB at the defaults, so that what a
 * leak or a second copy of the weights costs shows against the memory slack. The directory is removed when the process ends.
 */
function sc_synthetic_llm(int $vocab = 65536, int $hidden = 1024, int $layers = 6, int $inter = 2048, int $heads = 16, int $kv = 4): string
{
    static $made = [];
    $key = json_encode(func_get_args());
    if (isset($made[$key])) return $made[$key];
    $dir = sys_get_temp_dir() . '/sc-synth-' . getmypid() . '-' . count($made);
    mkdir($dir);
    register_shutdown_function(function () use ($dir) { array_map('unlink', glob("$dir/*")); @rmdir($dir); });
    $c = json_decode(file_get_contents(SC_DIR . '/data/llama-tiny/config.json'), true);
    $hd = intdiv($hidden, $heads);
    $c = ['hidden_size' => $hidden, 'intermediate_size' => $inter, 'num_attention_heads' => $heads, 'num_key_value_heads' => $kv, 'num_hidden_layers' => $layers,
        'head_dim' => $hd, 'vocab_size' => $vocab, 'max_position_embeddings' => 512] + $c;
    file_put_contents("$dir/config.json", json_encode($c));
    mt_srand(7);
    $block = [];
    for ($i = 0; $i < 1 << 18; $i++) $block[] = (mt_rand(-1000, 1000) / 1000) * 0.05;
    $blob = pack('g*', ...$block);
    $n = 1 << 20;   // bytes of $blob
    $off = 0;
    $rnd = function (array $shape) use ($blob, $n, &$off) {
        $bytes = array_product($shape) * 4;
        $s = '';
        while (strlen($s) < $bytes) { $take = min($n - $off, $bytes - strlen($s)); $s .= substr($blob, $off, $take); $off = ($off + $take + 4 * 977) % $n; $off -= $off % 4; }
        return Buffer::fromString($s)->view(DType::Float32, $shape);
    };
    $ones = fn(int $k) => Buffer::fromString(pack('g*', ...array_fill(0, $k, 1.0)))->view(DType::Float32, [$k]);
    $w = ['model.embed_tokens.weight' => $rnd([$vocab, $hidden]), 'model.norm.weight' => $ones($hidden)];
    for ($l = 0; $l < $layers; $l++) {
        $p = "model.layers.$l.";
        $w += [$p . 'input_layernorm.weight' => $ones($hidden), $p . 'post_attention_layernorm.weight' => $ones($hidden),
            $p . 'self_attn.q_proj.weight' => $rnd([$heads * $hd, $hidden]), $p . 'self_attn.k_proj.weight' => $rnd([$kv * $hd, $hidden]),
            $p . 'self_attn.v_proj.weight' => $rnd([$kv * $hd, $hidden]), $p . 'self_attn.o_proj.weight' => $rnd([$hidden, $heads * $hd]),
            $p . 'mlp.gate_proj.weight' => $rnd([$inter, $hidden]), $p . 'mlp.up_proj.weight' => $rnd([$inter, $hidden]), $p . 'mlp.down_proj.weight' => $rnd([$hidden, $inter])];
    }
    Skein\safetensors\save($w, "$dir/model.safetensors");
    return $made[$key] = $dir;
}

/** a result's values, from whichever device it is on */
function sc_flat(Tensor $t): array
{
    return flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
}
