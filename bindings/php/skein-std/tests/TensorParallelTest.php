<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Project;
use function Skein\models\load;

/** a Llama of $kv key/value heads ($heads query heads of $d features), 2 layers, deterministic weights, written as safetensors: the directory */
function tp_llama(int $heads, int $kv, int $d = 8): string
{
    $dir = sys_get_temp_dir() . "/skein-tp-llama-$heads-$kv-$d-" . getmypid();
    if (is_dir($dir)) return $dir;
    mkdir($dir);
    $cfg = json_decode(file_get_contents(__DIR__ . '/data/llama-tiny/config.json'), true);
    $hid = 128; $ff = 256; $vocab = 256;
    $cfg = ['head_dim' => $d, 'hidden_size' => $hid, 'intermediate_size' => $ff, 'num_attention_heads' => $heads, 'num_key_value_heads' => $kv, 'vocab_size' => $vocab, 'num_hidden_layers' => 2] + $cfg;
    file_put_contents("$dir/config.json", json_encode($cfg));
    $seed = 0;
    $w = function (array $shape, float $scale = 0.08) use (&$seed) {
        $seed++;
        $n = (int)array_product($shape);
        $v = [];
        for ($i = 0; $i < $n; $i++) $v[] = $scale * sin($i * 0.7071 + $seed * 1.618) * cos($i * 0.013 * $seed);
        return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
    };
    $t = ['model.embed_tokens.weight' => $w([$vocab, $hid], 1.0), 'model.norm.weight' => $w([$hid], 0.1)];
    for ($l = 0; $l < 2; $l++) {
        $p = "model.layers.$l.";
        $t += [
            $p . 'input_layernorm.weight' => $w([$hid], 1.0), $p . 'post_attention_layernorm.weight' => $w([$hid], 1.0),
            $p . 'self_attn.q_proj.weight' => $w([$heads * $d, $hid]), $p . 'self_attn.k_proj.weight' => $w([$kv * $d, $hid]),
            $p . 'self_attn.v_proj.weight' => $w([$kv * $d, $hid]), $p . 'self_attn.o_proj.weight' => $w([$hid, $heads * $d]),
            $p . 'mlp.gate_proj.weight' => $w([$ff, $hid]), $p . 'mlp.up_proj.weight' => $w([$ff, $hid]), $p . 'mlp.down_proj.weight' => $w([$hid, $ff]),
        ];
    }
    Skein\safetensors\save($t, "$dir/model.safetensors");
    return $dir;
}

t('tensor parallelism (tp round 3): a Llama step graph over ggml-cpu x 3 with the placement \'tensor\': whole key/value groups per device (8 key/value heads: 3, 3 and 2, their query heads with them), attention_kv per device over its heads, the caches held split on the devices between runs (resident: written in place, the caller\'s tensors not read again), two all-reduces a layer. Over a prompt and four decode steps the logits are one device\'s (Float32: within 1e-5) and so is every next token; placement() reports each device\'s heads of the caches and its part of the weights', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the ggml plugin's CPU device)\n"; return; }
    $m = load(tp_llama(16, 8), DType::Float32);
    $G = $m->decoder(64);
    $i64 = fn(array $v, array $shape) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape);
    $steps = function (Project $p) use ($m, $G, $i64) {
        $st = $m->newState(64);
        $out = [];
        foreach ([[range(1, 9), 0], [[17], 9], [[23], 10], [[5, 6, 7], 11], [[2], 14]] as [$toks, $pos]) {
            $lg = (new Buffer(4 * $m->vocabSize()))->view(DType::Float32, [1, $m->vocabSize()]);
            $nx = (new Buffer(8))->view(DType::Int64, [1]);
            $into = ['logits' => $lg, 'next' => $nx];
            foreach ($st as $n => $t) $into["out.$n"] = $t;
            $p->computeInto($G, $into, ['tokens' => $i64($toks, [count($toks)]), 'position' => $i64([$pos], [1])] + $st);
            $out[] = [$lg->toArray()[0], $nx->toArray()[0]];
        }
        return $out;
    };
    $one = $steps(new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']));
    $p = new Project(backend: 'auto', options: ['devices' => array_fill(0, 3, 'ggml:ggml-cpu:0'), 'placement' => 'tensor']);
    $tp = $steps($p);
    $worst = 0; $same = true;
    foreach ($tp as $s => [$l, $n]) {
        foreach ($l as $i => $v) $worst = max($worst, abs($v - $one[$s][0][$i]));
        $same = $same && $n === $one[$s][1];
    }
    check($same && $worst < 1e-5, sprintf('next tokens equal: %s, largest logit difference %.3g', $same ? 'yes' : 'no', $worst));
    $pl = $p->placement($G, ['tokens' => $i64([1], [1]), 'position' => $i64([0], [1])] + $m->newState(64));
    check($pl['resident'] === ['k.0', 'v.0', 'k.1', 'v.1'], 'resident: ' . json_encode($pl['resident']));
    check($pl['all_reduces'] === 4, 'all-reduces: ' . $pl['all_reduces']);
    $state = [];
    foreach ($pl['stages'] as $s) if (empty($s['host_in_place'])) $state[] = (int)$s['state'];
    // (each device's heads of the four caches, 3, 3 and 2 of 8: its state in those proportions)
    check(count($state) === 3 && $state[0] === $state[1] && abs($state[2] / $state[0] - 2 / 3) < 0.05, 'state per device: ' . json_encode($state));
});

t('tensor parallelism (tp round 3): a Generator over ggml-cpu x 3 with the placement \'tensor\', one sequence and slot pools: the tokens of one device for two prompts in turn (the second sequence reuses the caches the first left on the devices: the stale positions are never read)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: it needs the ggml plugin's CPU device)\n"; return; }
    $dir = tp_llama(16, 8);
    $ref = new Skein\models\Generator(load($dir, DType::Float32), 64, ['backend' => 'ggml', 'device' => 'ggml-cpu:0']);
    $want = [];
    foreach ([range(1, 20), range(40, 47)] as $prompt) { $o = []; foreach ($ref->generate($prompt, 10) as $t) $o[] = $t; $want[] = $o; }
    check(count(array_unique($want[0])) > 1, 'the model says more than one token: ' . json_encode($want));
    foreach ([0, 2] as $slots) {
        $g = new Skein\models\Generator($slots ? load($dir, DType::Float32, slots: $slots) : load($dir, DType::Float32), 64, ['backend' => 'auto', 'devices' => array_fill(0, 3, 'ggml:ggml-cpu:0'), 'placement' => 'tensor']);
        $got = [];
        foreach ([range(1, 20), range(40, 47)] as $prompt) { $o = []; foreach ($g->generate($prompt, 10) as $t) $o[] = $t; $got[] = $o; }
        check($got === $want, "slots $slots: " . json_encode([$got, $want]));
    }
});

t('tensor parallelism (tp round 3): device collectives (the ggml plugin\'s, through pinned host memory) over ggml-cuda:0 and ggml-cpu:0, the GPU\'s kernel against the CPU\'s host code of the same protocol: an MLP\'s all-reduce and an all-gather give the reference\'s values, run after run; a device that never arrives (either one) fails the run within its timeout, naming it, and nothing waits for ever; a device that fails on its own stops the others at once; the same group, reset, runs right after its failure', function () {
    $ggml = Skein\backends()['ggml'] ?? [];
    if (!in_array('ggml-cpu:0', $ggml, true) || !in_array('ggml-cuda:0', $ggml, true)) { echo "     (skipped: it needs ggml-cuda:0 and ggml-cpu:0)\n"; return; }
    $devs = ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0'];
    $H = 256; $F = 704; $R = 3;
    $w = fn($r, $c, $s) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.013 + $s) / 16, range(0, $r * $c - 1))))->view(DType::Float32, [$r, $c]);
    $x = new Skein\Input('x', DType::Float32, [$R, $H]);
    $lin = fn($a, $W) => new Skein\MatMul($a, new Skein\Permute($W, [1, 0]));
    $y = $lin(new Skein\Silu($lin($x, $w($F, $H, 1))) * $lin($x, $w($F, $H, 2)), $w($H, $F, 3)) + $x;
    $G = new Skein\Graph(['y' => $y, 'g' => $lin($x, $w($F, $H, 4))]);
    $in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i * 0.07), range(0, $R * $H - 1))))->view(DType::Float32, [$R, $H])];
    $ref = array_map(fn($t) => $t->toArray(), (new Project(backend: 'reference'))->compute($G, $in));
    $diff = function (array $a, array $b) { $m = 0; foreach ($a as $r => $row) foreach ($row as $c => $v) $m = max($m, abs($v - $b[$r][$c])); return $m; };
    $p = new Project(backend: 'auto', options: ['devices' => $devs, 'placement' => 'tensor']);
    for ($rep = 0; $rep < 3; $rep++) {
        $got = $p->compute($G, $in);
        check($diff($got[0]->toArray(), $ref[0]) < 1e-4 && $diff($got[1]->toArray(), $ref[1]) < 1e-4, "run $rep: " . $diff($got[0]->toArray(), $ref[0]) . ', ' . $diff($got[1]->toArray(), $ref[1]));
    }
    $kinds = array_column($p->placement($G, $in)['collectives'], 'kind');
    check($kinds === ['all-reduce', 'all-gather'], 'collectives: ' . json_encode($kinds));
    foreach ([1, 0] as $late) {
        $q = new Project(backend: 'auto', options: ['devices' => $devs, 'placement' => 'tensor', 'tp_timeout_ms' => 300, 'tp_test_late_rank' => $late]);
        $G1 = new Skein\Graph(['y' => $y]);
        $t0 = microtime(true);
        $msg = 'ran';
        try { $q->compute($G1, $in); } catch (Throwable $e) { $msg = $e->getMessage(); }
        check(microtime(true) - $t0 < 10 && preg_match("/waited 300 ms at collective \\d+ .*for device $late, which never arrived/", $msg), sprintf('late %d after %.2f s: %s', $late, microtime(true) - $t0, $msg));
    }
    // (a device that fails on its own stops the others at once, not after their timeout; both devices' errors are told)
    foreach ([1, 0] as $bad) {
        $q = new Project(backend: 'auto', options: ['devices' => $devs, 'placement' => 'tensor', 'tp_timeout_ms' => 60000, 'tp_test_fail_rank' => $bad]);
        $G2 = new Skein\Graph(['y' => $y]);
        $t0 = microtime(true);
        $msg = 'ran';
        try { $q->compute($G2, $in); } catch (Throwable $e) { $msg = $e->getMessage(); }
        check(microtime(true) - $t0 < 10 && str_contains($msg, "device $bad (") && str_contains($msg, 'tp_test_fail_rank'), sprintf('fail %d after %.2f s: %s', $bad, microtime(true) - $t0, $msg));
        try { $after = $q->compute($G2, $in)[0]->toArray(); } catch (Throwable $e) { check(false, "fail $bad, the next run: " . $e->getMessage()); }
        check($diff($after, $ref[0]) < 1e-4, "fail $bad, the next run: " . $diff($after, $ref[0]));
    }
    // (the hook makes the group's first run late only: the same group, reset, runs the second)
    $q = new Project(backend: 'auto', options: ['devices' => $devs, 'placement' => 'tensor', 'tp_timeout_ms' => 300, 'tp_test_late_rank' => 1]);
    $G3 = new Skein\Graph(['y' => $y]);
    $failed = false;
    try { $q->compute($G3, $in); } catch (Throwable $e) { $failed = true; }
    check($failed, 'the first run did not fail');
    try { $after = $q->compute($G3, $in)[0]->toArray(); } catch (Throwable $e) { check(false, 'the same group after its failure: ' . $e->getMessage()); }
    check($diff($after, $ref[0]) < 1e-4, 'the same group after its failure: ' . $diff($after, $ref[0]));
});

t('tensor parallelism (stall fix): a Generator over every ggml-cuda device (two or more) with the placement \'tensor\', its first rank held back at the start of each run: the other ranks reach their collective and spin, and must not deadlock the rank that comes late (a device\'s kernel spinning in a collective blocks the driver call of the next kernel its host thread loads, which holds ggml-cuda\'s launch mutex, which the late rank\'s thread needs to launch its own collective: the group stalled for tp_timeout_ms before; now no rank launches a collective before every rank\'s host reached it)', function () {
    $cuda = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda:')));
    if (count($cuda) < 2) { echo "     (skipped: it needs two ggml-cuda devices)\n"; return; }
    $devs = array_map(fn($d) => "ggml:$d", array_slice($cuda, 0, 3));
    $dir = tp_llama(16, 8);
    $tokens = function (array $opts) use ($dir, $devs) {
        $g = new Skein\models\Generator(load($dir, DType::Float32), 64, ['backend' => 'auto', 'devices' => $devs, 'placement' => 'tensor'] + $opts);
        $got = [];
        foreach ([range(1, 20), range(40, 47)] as $prompt) { $o = []; foreach ($g->generate($prompt, 10) as $t) $o[] = $t; $got[] = $o; }
        return $got;
    };
    $want = $tokens([]);
    $t0 = microtime(true);
    $got = $tokens(['tp_test_delay_rank' => 0, 'tp_test_delay_ms' => 300, 'tp_timeout_ms' => 20000]);
    check($got === $want && microtime(true) - $t0 < 15, sprintf('%.1f s: %s', microtime(true) - $t0, json_encode($got)));
});
