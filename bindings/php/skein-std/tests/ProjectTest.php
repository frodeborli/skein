<?php
use Buffers\DType;
use Skein\{Graph, Project};
use function Skein\models\load;
use function Skein\text\next_token_batch;

/** the ggml devices worth a test of their own (no RPC) */
function project_ggml_devices(): array
{
    return array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
}

/** a result's values, from whichever device it is on */
function project_flat(Buffers\Tensor $t): array
{
    return flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
}

/** a forward pass of a tiny model on one target, and its inputs */
function project_forward(string $name, string $backend, ?string $device, int $n = 8): array
{
    $row = []; for ($i = 0; $i <= $n; $i++) $row[] = ($i * 7 + 3) % 100;
    $g = load(__DIR__ . "/data/$name")->forward($n);
    $g = $device === null ? $g->withBackend($backend) : $g->withBackend($backend, ['device' => $device]);
    return [$g, ['tokens' => next_token_batch($row)['tokens']]];
}

t('project: memory() splits each device of a plan into weights, state and working memory, adding up to what the backend reports (every device; a placed graph against its placement estimate)', function () {
    $targets = [['reference', null]];
    foreach (project_ggml_devices() as $d) $targets[] = ['ggml', $d];
    foreach ($targets as [$be, $dev]) {
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            [$g, $in] = project_forward($name, $be, $dev);
            $g->compute($in);
            $mem = $g->memory();
            check(count($mem) === 1, "$name on $be:$dev: one device, got " . json_encode(array_keys($mem)));
            foreach ($mem as $t => $m) {
                check($m['source'] === 'plan' && $m['resident'], "$name on $t: " . json_encode($m));
                check($m['weights'] + $m['working'] === $m['plan_memory'], "$name on $t: weights {$m['weights']} + working {$m['working']} != plan memory {$m['plan_memory']}");
                check($m['total'] === $m['weights'] + $m['working'] + $m['state'], "$name on $t: total");
                if ($be === 'ggml' && !str_starts_with($dev, 'ggml-cpu')) check($m['weights'] > 0, "$name on $t: no weights counted");
            }
        }
    }
    // a Generator's step graph: its KV cache is state on the device it lives on
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => !str_starts_with($d, 'ggml-cpu')));
    if ($gpu) {
        $m = load(__DIR__ . '/data/llama-tiny');
        $gen = new Skein\models\Generator($m, 32, ['backend' => 'ggml', 'device' => $gpu[0]]);
        foreach ([5, 17, 3] as $tok) $gen->step($tok);
        $p = Project::default()->memory();
        $seen = false;
        foreach ($p['graphs'] as $h) foreach ($h['memory'] as $t => $x) if ($t === "ggml:$gpu[0]" && $x['state'] > 0) $seen = true;
        check($seen, 'the Generator\'s KV cache is not counted as state on ' . $gpu[0] . ': ' . json_encode($p['graphs']));
    }
    // placed over a GPU and the CPU: per device the placement's estimate next to the compiled stages' own numbers
    if ($gpu && in_array('ggml-cpu:0', project_ggml_devices(), true)) {
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            $row = []; for ($i = 0; $i <= 32; $i++) $row[] = ($i * 7 + 3) % 100;
            $g = load(__DIR__ . "/data/$name")->forward(32)->withBackend('auto', ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']]);
            $in = ['tokens' => next_token_batch($row)['tokens']];
            $g->compute($in);
            $pl = $g->placement($in);
            $mem = $g->memory();
            $est = [];
            foreach ($pl['stages'] as $s) {
                if ($s['host_in_place']) continue;
                $e = &$est[$s['target']];
                $e = ['weights' => ($e['weights'] ?? 0) + $s['weights'], 'state' => ($e['state'] ?? 0) + $s['state'], 'activations' => ($e['activations'] ?? 0) + $s['activations'] + $s['workspace']];
                unset($e);
            }
            check(array_keys($est) == array_intersect(array_keys($est), array_keys($mem)), "$name placed: devices " . json_encode(array_keys($mem)) . ' for ' . json_encode(array_keys($est)));
            foreach ($est as $t => $e) {
                $m = $mem[$t];
                check($m['estimate'] == $e, "$name placed on $t: the estimate " . json_encode($m['estimate']) . ' is not the placement\'s ' . json_encode($e));
                check($m['state'] === $e['state'] && $m['source'] === 'plan', "$name placed on $t: " . json_encode($m));
                check($m['weights'] + $m['working'] <= $m['plan_memory'], "$name placed on $t: weights + working above what the stages report");
            }
        }
    }
});

t('project: a graph without a project computes as before; an attached one gives the same results and is listed with its runs', function () {
    $dev = project_ggml_devices()[0] ?? null;
    [$g, $in] = $dev ? project_forward('llama-tiny', 'ggml', $dev) : project_forward('llama-tiny', 'reference', null);
    $a = project_flat($g->compute($in, 'logits')[0]);
    $p = new Project();
    $pg = $p->attach($g, 'tiny', 'interactive');
    $b = project_flat($pg->compute($in, 'logits')[0]);
    check($a === $b, 'the attached graph computed other values');
    $pg->compute($in);
    $m = $p->memory();
    check(count($m['graphs']) === 1 && $m['graphs'][0]['name'] === 'tiny' && $m['graphs'][0]['rank'] === 'interactive' && $m['graphs'][0]['runs'] === 2 && $m['graphs'][0]['running'] === 0, json_encode($m['graphs']));
    check($m['leases'] === 2 && $m['refused'] === 0, json_encode($m));
    $d = $g->withMetadata(['x' => '1']);   // graphs derived from an attached one stay attached; from an unattached one, not
    $pg->withMetadata(['x' => '1'])->compute($in);
    check(count($p->memory()['graphs']) === 1, 'a derived graph that is gone is still listed');
    unset($pg);
    check($p->memory()['graphs'] === [], 'a released graph is still listed');
    // models: Project::load() names and ranks every graph the model makes
    $model = $p->load(__DIR__ . '/data/qwen3_5-tiny', rank: 'background');
    $gen = new Skein\models\Generator($model, 16, $dev ? ['backend' => 'ggml', 'device' => $dev] : ['backend' => 'reference']);
    $gen->step(5);
    $names = array_unique(array_column($p->memory()['graphs'], 'name'));
    check($names === ['qwen3_5-tiny'] && $p->memory()['graphs'][0]['rank'] === 'background', json_encode($p->memory()['graphs']));
    try { $p->setBudget('no-such-device', '1G'); check(false, 'an unknown device was taken'); } catch (ValueError $e) { check(str_contains($e->getMessage(), "No device 'no-such-device'"), $e->getMessage()); }
    try { $p->setBudget('cpu', '12 parsecs'); check(false, 'a bad size was taken'); } catch (ValueError $e) { check(str_contains($e->getMessage(), "'12 parsecs'"), $e->getMessage()); }
});

t('project: weights moved to host memory and back, and dropped and read again, give bit-identical results on every ggml device', function () {
    $devs = project_ggml_devices();
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ($devs as $dev) {
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            foreach ([DType::Float32, DType::Float16] as $dt) {
                $row = []; for ($i = 0; $i <= 8; $i++) $row[] = ($i * 7 + 3) % 100;
                $g = load(__DIR__ . "/data/$name", $dt)->forward(8)->withBackend('ggml', ['device' => $dev]);
                $in = ['tokens' => next_token_batch($row)['tokens']];
                $want = project_flat($g->compute($in, 'logits')[0]);
                foreach (['host', 'drop', 'host', 'device', 'drop'] as $where) {
                    $g->reside($where);
                    $m = array_values($g->memory())[0];
                    if ($where !== 'device' && !($where === 'host' && str_starts_with($dev, 'ggml-cpu'))) check(!$m['resident'] || $m['weights'] === 0, "$name {$dt->name} on $dev after reside('$where'): still resident " . json_encode($m));
                    $got = project_flat($g->compute($in, 'logits')[0]);
                    check($got === $want, "$name {$dt->name} on $dev: other results after reside('$where')");
                    check(array_values($g->memory())[0]['resident'], "$name {$dt->name} on $dev: the run did not bring the weights back");
                }
                // round 49: 'drop' leaves nothing in host memory for weights that are the file's tensors as they are (round 48 kept a copy: the plan
                // looked for the captured tensors after compile, when it no longer has them); 'host' keeps them all
                if ($dt === DType::Float32 && !str_starts_with($dev, 'ggml-cpu')) {
                    $g->reside('drop');
                    $m = array_values($g->memory())[0];
                    check($m['kept_in_host'] <= 0.05 * $m['weights'], "$name on $dev: reside('drop') kept {$m['kept_in_host']} of {$m['weights']} bytes in host memory");   // (only weights transformed on upload)
                    $g->reside('device');
                    $g->reside('host');
                    $m = array_values($g->memory())[0];
                    check($m['kept_in_host'] >= $m['weights'] * 0.9, "$name on $dev: reside('host') kept only {$m['kept_in_host']} of {$m['weights']} bytes");
                    $g->reside('spill');
                    check(array_values($g->memory())[0]['kept_in_host'] === 0, "$name on $dev: reside('spill') kept bytes in host memory");
                    check(project_flat($g->compute($in, 'logits')[0]) === $want, "$name on $dev: other results after the spill directory");
                }
            }
        }
        // a model's graphs share weights: moving them through one graph moves them for the Generator too; its tokens stay the same
        $m = load(__DIR__ . '/data/llama-tiny');
        $gen = new Skein\models\Generator($m, 32, ['backend' => 'ggml', 'device' => $dev]);
        $a = iterator_to_array($gen->generate([5, 17, 3], 6), false);
        $gen->reset();
        $gen->graph()->reside('drop');
        $b = iterator_to_array($gen->generate([5, 17, 3], 6), false);
        check($a === $b, "llama-tiny on $dev: tokens " . json_encode($b) . ' after the weights were dropped, ' . json_encode($a) . ' before');
    }
    try { $g->reside('moon'); check(false, 'a bad place was taken'); } catch (ValueError $e) { check(str_contains($e->getMessage(), "'moon'"), $e->getMessage()); }
});

t('project: weights one graph shares with another that also has its own: moved off through either graph and back, in any order, the results stay bit-identical (every ggml device)', function () {
    $devs = project_ggml_devices();
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    $rng = new Skein\train\Rng(seed: 7);
    [$w1] = Skein\nn\init\linear(64, 64, $rng, bias: false);
    [$w2] = Skein\nn\init\linear(64, 32, $rng, bias: false);
    $x = new Skein\Input('x', DType::Float32, [4, 64]);
    $h = Skein\matmul($x, Skein\permute_dims($w1, [1, 0]));
    $xv = Skein\nn\init\uniform([4, 64], $rng, -1.0, 1.0);
    foreach ($devs as $dev) {
        $g1 = (new Graph(['y' => $h]))->withBackend('ggml', ['device' => $dev]);
        $g2 = (new Graph(['y' => Skein\matmul($h, Skein\permute_dims($w2, [1, 0]))]))->withBackend('ggml', ['device' => $dev]);   // w1 shared with g1, w2 its own
        $want1 = project_flat($g1->compute(['x' => $xv])[0]);
        $want2 = project_flat($g2->compute(['x' => $xv])[0]);
        foreach ([['g2', 'host', 'g1'], ['g2', 'drop', 'g2'], ['g1', 'host', 'g2'], ['g1', 'drop', 'g1'], ['g2', 'host', 'g2']] as [$via, $where, $first]) {
            ($via === 'g1' ? $g1 : $g2)->reside($where);
            $order = $first === 'g1' ? [$g1, $g2] : [$g2, $g1];
            foreach ($order as $g) {
                $got = project_flat($g->compute(['x' => $xv])[0]);
                check($got === ($g === $g1 ? $want1 : $want2), "$dev: other results after reside('$where') through $via, $first run first");
            }
        }
        unset($g1);   // the maker of the shared weights goes while they are away: the other graph still runs
        $g2->reside('drop');
        check(project_flat($g2->compute(['x' => $xv])[0]) === $want2, "$dev: the shared weights' maker released while they were away");
    }
});

/** a stream that is always readable (a fiber that only yields to the others: run_fibers() resumes it at once) */
function project_ready_stream()
{
    static $s = null;
    if ($s === null) { $s = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP); fwrite($s[1], 'x'); }
    return $s[0];
}

/** a model of a tiny test checkpoint attached to $p, and a Generator of it on $opts */
function project_tiny(Project $p, string $name, string $rank, array $opts): Skein\models\Generator
{
    return new Skein\models\Generator($p->load(__DIR__ . "/data/$name", $name, $rank), 32, $opts);
}

/** greedy tokens of a fresh sequence */
function project_tokens(Skein\models\Generator $g, array $prompt, int $n): array
{
    $g->reset();
    return iterator_to_array($g->generate($prompt, $n), false);
}

/** the largest total a model's graphs hold on a target in a project */
function project_held(Project $p, string $name, string $target): int
{
    $mem = 0;
    foreach ($p->memory()['graphs'] as $h) if ($h['name'] === $name) foreach ($h['memory'] as $t => $x) if ($t === $target) $mem = max($mem, $x['weights'] + $x['working'] + $x['state']);
    return $mem;
}

t('project: eviction on every ggml device: two models that do not fit a budget together both run, alternating, with the tokens they give alone; on host memory (the CPU, Apple\'s unified memory) only weights read again from their files leave memory, and explain() says so', function () {
    $devs = project_ggml_devices();
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ($devs as $dev) {
        $opts = ['backend' => 'ggml', 'device' => $dev];
        $alone = [];
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $n) $alone[$n] = project_tokens(new Skein\models\Generator(load(__DIR__ . "/data/$n"), 32, $opts), [5, 17, 3], 6);
        $p = new Project();
        $a = project_tiny($p, 'llama-tiny', 'normal', $opts);
        $b = project_tiny($p, 'qwen3_5-tiny', 'background', $opts);
        project_tokens($a, [5, 17, 3], 6);
        project_tokens($b, [5, 17, 3], 6);
        $target = "ggml:$dev";
        $ha = project_held($p, 'llama-tiny', $target); $hb = project_held($p, 'qwen3_5-tiny', $target);
        $p->setBudget($dev, (string)(max($ha, $hb) + (min($ha, $hb) >> 2)));   // one at a time, with room to spare, not both
        foreach ([1, 2, 3] as $round) {
            check(project_tokens($a, [5, 17, 3], 6) === $alone['llama-tiny'], "llama-tiny on $dev, round $round: other tokens");
            check(project_tokens($b, [5, 17, 3], 6) === $alone['qwen3_5-tiny'], "qwen3_5-tiny on $dev, round $round: other tokens");
        }
        $x = $p->explain();
        check(substr_count($x, "moved 'llama-tiny'") >= 2 && substr_count($x, "moved 'qwen3_5-tiny'") >= 2 && str_contains($x, "brought 'llama-tiny' back"), "$dev: the moves are not in explain():\n$x");
        if (str_starts_with($dev, 'ggml-cpu') || str_contains($dev, 'metal')) check(str_contains($x, 'frees nothing here') && str_contains($x, 'This device shares host memory'), "$dev: explain() does not say what host memory means:\n$x");
        check(!str_contains($x, 'from the spill directory'), "$dev: a restore names the spill directory, which the project does not have (round 49: rounding was counted as spilled):\n$x");
        check($p->memory()['refused'] === 0, "$dev: a run was refused");
    }
});

t('project: eviction order: an idle background model\'s weights go before an idle normal one\'s, even when it ran more recently (real models)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $H = getenv('HOME');
    $dirs = ['smollm2' => "$H/models/smollm2-135m", 'qwen2.5' => "$H/models/qwen2.5-0.5b", 'qwen3' => "$H/models/qwen3-0.6b"];
    if (!$gpu || array_filter($dirs, fn($d) => !is_dir($d))) { echo "     (skipped: it needs ggml-cuda and ~/models/smollm2-135m, qwen2.5-0.5b, qwen3-0.6b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $p = new Project();
    $g = [];
    foreach (['qwen2.5' => 'normal', 'smollm2' => 'background', 'qwen3' => 'interactive'] as $n => $r) $g[$n] = new Skein\models\Generator($p->load($dirs[$n], $n, $r), 64, $opts);
    $want = [];
    foreach ($g as $n => $x) $want[$n] = project_tokens($x, [9707, 11, 1879], 3);   // no budget yet: all three on the card
    $h = []; foreach ($g as $n => $_) $h[$n] = project_held($p, $n, "ggml:$gpu[0]");
    $p->setBudget($gpu[0], (string)($h['qwen2.5'] + $h['qwen3'] + ($h['smollm2'] >> 1)));   // two of them, not three
    $g['smollm2']->graph()->reside('drop'); $g['qwen3']->graph()->reside('drop');           // qwen3 off; then: qwen2.5 runs, smollm2 runs (most recent)
    check(project_tokens($g['qwen2.5'], [9707, 11, 1879], 3) === $want['qwen2.5'], 'qwen2.5 tokens');
    check(project_tokens($g['smollm2'], [9707, 11, 1879], 3) === $want['smollm2'], 'smollm2 tokens');
    check(project_tokens($g['qwen3'], [9707, 11, 1879], 3) === $want['qwen3'], 'qwen3 tokens');   // room for it: one of the two goes
    $x = $p->explain();
    check(str_contains($x, "moved 'smollm2' (background, idle) off") && !str_contains($x, "moved 'qwen2.5'"), "the normal model moved, or the background one did not:\n$x");
    $res = [];
    foreach ($p->memory()['graphs'] as $e) foreach ($e['memory'] as $t => $m) if ($t === "ggml:$gpu[0]" && $m['weights'] > 0) $res[$e['name']] = $m['resident'];   // (a Generator's reset graph has no weights)
    check($res['qwen2.5'] && $res['qwen3'] && !$res['smollm2'], json_encode($res));
});

t('project: two real models over a budget on one GPU take turns: each run moves the other off, tokens identical to running alone; explain() says what moved, when, why and what bringing it back costs', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['qwen3' => getenv('HOME') . '/models/qwen3-0.6b', 'qwen2.5' => getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !is_dir($dirs['qwen3']) || !is_dir($dirs['qwen2.5'])) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen3-0.6b, ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $prompt = [9707, 11, 1879];
    $alone = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens(new Skein\models\Generator(load($d), 64, $opts), $prompt, 4);
    $p = new Project([$gpu[0] => ['budget' => '3200M']]);   // either fits, not both (2.8 GB and 1.8 GB of weights)
    $a = new Skein\models\Generator($p->load($dirs['qwen3'], 'qwen3', 'interactive'), 64, $opts);
    $b = new Skein\models\Generator($p->load($dirs['qwen2.5'], 'qwen2.5', 'background'), 64, $opts);
    foreach ([1, 2, 3] as $round) {
        check(project_tokens($a, $prompt, 4) === $alone['qwen3'], "qwen3, round $round: other tokens");
        check(project_tokens($b, $prompt, 4) === $alone['qwen2.5'], "qwen2.5, round $round: other tokens");
    }
    $x = $p->explain();
    echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
    check(preg_match_all("/moved '(qwen3|qwen2\.5)' \((interactive|background), idle\) off $gpu[0]: .* of weights, dropped \(read again from its file\), in .*, to make room for '(qwen3|qwen2\.5)'/", $x) >= 5, "five moves expected:\n$x");
    check(str_contains($x, 'Bringing it back: about') && str_contains($x, "brought 'qwen3' back to $gpu[0]") && str_contains($x, 'from host memory or their files:'), "restore costs missing:\n$x");
    check($p->memory()['refused'] === 0, 'a run was refused');
});

t('project: priorities: while an interactive model generates, its runs go before a background job\'s; the background job slows down and recovers after (fibers)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => getenv('HOME') . '/models/smollm2-135m', 'batch' => getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda and ~/models/smollm2-135m, ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $chatAlone = project_tokens(new Skein\models\Generator(load($dirs['chat']), 128, $opts), [1, 2, 3], 40);
    $p = new Project();
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 128, $opts);
    $batch = new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $opts);
    project_tokens($chat, [1, 2, 3], 4); project_tokens($batch, [1, 2, 3], 4);   // (compiled, timed: the runs go asynchronously from here)
    $t = [];      // when each background token came
    $chatT = [];  // when each chat token came
    $start = null;
    [$res] = run_fibers([
        'batch' => function () use ($batch, &$t) {
            $batch->reset();
            foreach ($batch->generate([1, 2, 3], 300) as $tok) $t[] = hrtime(true);
            return true;
        },
        'chat' => function () use ($chat, &$t, &$chatT, &$start) {
            while (count($t) < 100) Fiber::suspend(project_ready_stream());   // the background job runs alone first
            $start = hrtime(true);
            $chat->reset();
            $out = [];
            foreach ($chat->generate([1, 2, 3], 40) as $tok) { $out[] = $tok; $chatT[] = hrtime(true); }
            return $out;
        },
    ]);
    check($res['chat'] === $chatAlone, 'the chat model gave other tokens: ' . json_encode($res['chat']));
    $end = end($chatT);
    $rate = fn($a, $b) => count(array_filter($t, fn($x) => $x >= $a && $x < $b)) / (($b - $a) / 1e9);
    $before = $rate($t[20], $start); $during = $rate($start, $end); $after = $rate($end, end($t));
    $chatRate = count($chatT) / (($end - $start) / 1e9);
    printf("     (background tokens/s: alone %.0f, while the chat runs %.0f, after %.0f; chat tokens/s %.0f)\n", $before, $during, $after, $chatRate);
    check($during < 0.8 * $before, sprintf('the background job did not slow down: %.0f tokens/s alone, %.0f during the chat', $before, $during));
    check($after > 0.8 * $before, sprintf('the background job did not recover: %.0f tokens/s alone, %.0f after the chat', $before, $after));
    check($chatRate > $during, sprintf('the chat (%.0f tokens/s) did not go before the background job (%.0f)', $chatRate, $during));
});

t('project: waiting: a run that waits longer than the lease timeout is refused, naming who holds the device; with timeout 0 at once; a waiting fiber that is cancelled leaves the queue', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['a' => getenv('HOME') . '/models/qwen2.5-0.5b', 'b' => getenv('HOME') . '/models/smollm2-135m'];
    if (!$gpu || !is_dir($dirs['a']) || !is_dir($dirs['b'])) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen2.5-0.5b, ~/models/smollm2-135m)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $long = array_map(fn($i) => 100 + $i % 1000, range(1, 1500));   // a's prompt: runs long enough to be in flight when the late run asks
    // (a Generator in a project keeps its token and position in host memory and zeroes its states with a run of the project: a write to the
    // device would wait, blocking every fiber, for the run in flight there, and the late run would ask only after the busy one is done)
    $late = fn(Project $p) => new Skein\models\Generator($p->load($dirs['b'], 'late', 'background'), 64, $opts);
    foreach ([0.001, 0.0] as $timeout) {
        $p = new Project(leaseTimeout: $timeout);
        $a = new Skein\models\Generator($p->load($dirs['a'], 'busy', 'background'), 2048, $opts);
        $b = $late($p);
        project_tokens($a, $long, 2); project_tokens($b, [1, 2, 3], 3);   // (compiled and timed: asynchronous from here)
        // (the busy model's prompt is several runs: should a gap between them outlast its hold on the device (a loaded machine), the late run
        // gets its turn and the busy one is refused instead; that race is the machine's, so it is tried again, at most three times)
        for ($try = 1; $try <= 3; $try++) {
            $err = $busyErr = null;
            run_fibers([
                'a' => function () use ($a, $long, &$busyErr) {
                    try { return project_tokens($a, $long, 2); } catch (Skein\DoesNotFitException $e) { $busyErr = $e; return null; }
                },
                'b' => function () use ($b, &$err) {
                    try { return project_tokens($b, [1, 2, 3], 3); } catch (Skein\DoesNotFitException $e) { $err = $e; return null; }
                },
            ]);
            if (!$busyErr) break;
            echo "     (timeout $timeout, try $try: the busy model was refused between its runs: " . substr($busyErr->getMessage(), 0, 120) . "...)\n";
        }
        check(!$busyErr, "timeout $timeout: the busy model was refused three times: " . $busyErr?->getMessage());
        check($err !== null, "timeout $timeout: the late run was not refused: " . $p->explain());
        $m = $err->getMessage();
        $want = $timeout > 0 ? "'late' (background) waited " : "'late' (background) could not get its turn on $gpu[0]";
        check(str_contains($m, $want) && str_contains($m, "'busy' (background, running"), "timeout $timeout: $m");
        if ($timeout > 0) echo "     (the message: $m)\n";
        check($err->breakdown['graph'] === 'late' && isset($err->breakdown['held']), json_encode($err->breakdown));
    }
    // a waiting fiber that is cancelled (the waiter throws): its run leaves the queue, the others go on
    $p = new Project();
    $a = new Skein\models\Generator($p->load($dirs['a'], 'busy', 'background'), 2048, $opts);
    $b = $late($p);
    project_tokens($b, [1, 2, 3], 3);
    $want = project_tokens($a, $long, 2);
    $prev = Skein\waiter();
    Skein\set_waiter(fn($s) => Fiber::suspend($s));
    try {
        $fa = new Fiber(fn() => project_tokens($a, $long, 2));
        $fb = new Fiber(function () use ($b) { try { project_tokens($b, [1, 2, 3], 3); } catch (RuntimeException $e) { return $e->getMessage(); } return 'ran'; });
        $sa = $fa->start();
        $sb = $fb->start();
        check(!$fb->isTerminated() && str_contains($p->explain(), "Waiting now\n  'late'"), 'the late run does not wait: ' . $p->explain());
        $fb->throw(new RuntimeException('cancelled by the caller'));
        check($fb->isTerminated() && $fb->getReturn() === 'cancelled by the caller', 'the cancelled fiber did not end');
        check(!str_contains($p->explain(), 'Waiting now'), 'the cancelled run is still waiting: ' . $p->explain());
        while (!$fa->isTerminated()) { $r = [$sa]; $w = $e = null; stream_select($r, $w, $e, 30); $sa = $fa->resume(); }
        check($fa->getReturn() === $want, 'the other fiber gave other tokens');
    } finally {
        Skein\set_waiter($prev);
    }
});

t('project: dynamic batching and slot pools in a project: a Generator with slots serves sequences from fibers as coalesced runs (one lease each), with the tokens it gives outside a project', function () {
    $dev = array_values(array_filter(project_ggml_devices(), fn($d) => !str_starts_with($d, 'ggml-cpu')))[0] ?? (project_ggml_devices()[0] ?? null);
    if (!$dev) { echo "     (skipped: no ggml backend)\n"; return; }
    $opts = ['backend' => 'ggml', 'device' => $dev];
    $prompts = [[5, 17, 3], [9, 2], [4, 4, 8, 1], [7, 7], [3, 1, 4, 1, 5]];
    $run = function (?Project $p) use ($opts, $prompts) {
        $m = $p ? $p->load(__DIR__ . '/data/llama-tiny', 'pool') : load(__DIR__ . '/data/llama-tiny');
        $m->config(['slots' => 3, 'priority' => 'fastest']);   // (dynamic batching: not under the tests' default 'accurate', which is deterministic)
        $g = new Skein\models\Generator($m, 32, $opts);
        [$res] = run_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate($prompts[$k], 6), false), array_keys($prompts)));
        return [$res, $g->stats()['batching']];
    };
    [$want] = $run(null);
    $p = new Project([$dev => ['budget' => '2G']]);
    [$got, $st] = $run($p);
    check($got === $want, 'other tokens in the project: ' . json_encode($got) . ' want ' . json_encode($want));
    check($st['coalesced_calls'] > $st['coalesced_runs'], 'not coalesced: ' . json_encode($st));
    $leases = $p->memory()['leases'];
    check($leases < $st['coalesced_calls'], "a lease per call ($leases leases, {$st['coalesced_calls']} calls in {$st['coalesced_runs']} runs), not per run");
});

t('project: a long interactive conversation pushes an idle background job\'s KV cache off the card to host memory (after its weights), and the job\'s tokens are unchanged when it goes on (real models, step 7)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['batch' => getenv('HOME') . '/models/qwen2.5-0.5b', 'chat' => getenv('HOME') . '/models/qwen3-0.6b'];
    if (!$gpu || !is_dir($dirs['batch']) || !is_dir($dirs['chat'])) { echo "     (skipped: it needs ggml-cuda, ~/models/qwen2.5-0.5b and ~/models/qwen3-0.6b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $prompt = [9707, 11, 1879, 374, 264];
    $alone = iterator_to_array((new Skein\models\Generator(load($dirs['batch']), 4096, $opts))->generate($prompt, 12), false);
    $p = new Project();
    $batch = new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 4096, $opts);
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 8192, $opts + ['prefillChunk' => 64]);
    $long = array_map(fn($i) => 100 + $i % 500, range(1, 600));
    $job = $batch->generate($prompt, 12);
    $got = [];
    foreach ($job as $t) { $got[] = $t; if (count($got) === 5) break; }   // the job is half way: its KV cache holds 9 positions
    project_tokens($chat, $long, 20);
    $max = fn(string $n, string $k) => max(array_merge([0], ...array_map(fn($h) => $h['name'] === $n ? array_column($h['memory'], $k) : [], $p->memory()['graphs'])));
    // room for the chat alone and half the job's state: its weights go first, then its state
    $p->setBudget($gpu[0], (string)($max('chat', 'weights') + $max('chat', 'state') + $max('chat', 'working') + intdiv($max('batch', 'state'), 2)));
    project_tokens($chat, $long, 20);   // the conversation goes on
    $x = $p->explain();
    check(str_contains($x, "moved the state of 'batch' (background, idle) off $gpu[0] to host memory"), "the job's state did not move:\n$x");
    check(str_contains($x, "'batch' (background, idle") && str_contains($x, 'moved to host memory; its next run brings it back'), "explain() does not say where the job's state is:\n$x");
    $job->next();
    while ($job->valid()) { $got[] = $job->current(); $job->next(); }
    check($got === $alone, 'the job gave other tokens after its state came back: ' . json_encode($got) . ' alone ' . json_encode($alone));
    check(str_contains($p->explain(), "brought the state of 'batch' back to $gpu[0]"), $p->explain());
    check(!str_contains($p->explain(), "to make room for 'chat' (interactive") || !preg_match("/moved 'chat' \\(interactive, idle\\)[^\\n]*to make room for 'chat'/", $p->explain()), "a model made room for itself:\n" . $p->explain());
});
t('project: a graph compiled while another graph of the same weights has them moved off brings them back and runs (every ggml device; round 50: the compile took a lock that bringing them back takes too, and the process hung)', function () {
    foreach (project_ggml_devices() as $dev) {
        $m = load(__DIR__ . '/data/llama-tiny');
        $row = []; for ($i = 0; $i <= 12; $i++) $row[] = ($i * 7 + 3) % 100;
        $in = fn(int $n) => ['tokens' => next_token_batch(array_slice($row, 0, $n + 1))['tokens']];
        $want = project_flat($m->forward(8)->withBackend('reference')->compute($in(8))[0]);
        $g4 = $m->forward(4)->withBackend('ggml', ['device' => $dev]);
        $g4->compute($in(4));
        foreach (['host', 'drop'] as $where) {
            $g4->reside($where);
            $g8 = $m->forward(8)->withBackend('ggml', ['device' => $dev]);   // (a new plan of the same weights)
            $got = project_flat($g8->compute($in(8))[0]);
            check(count($got) > 0, "$dev $where: no result");
            close($got, $want, 1e-3, "$dev $where");
            unset($g8);
        }
    }
});
t('project: two real models placed over the 3090 and the CPU, over the card\'s budget together, are arranged instead of swapped: the interactive one on the card, the background one mostly on the CPU; nothing moves between turns, tokens as alone; explain() says why (step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => getenv('HOME') . '/models/qwen3-0.6b', 'batch' => getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $prompt = [9707, 11, 1879];
    $alone = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens(new Skein\models\Generator(load($d), 512, ['backend' => 'ggml', 'device' => $gpu[0]]), $prompt, 6);
    $p = new Project([$gpu[0] => ['budget' => '3200M']]);   // either fits, not both (2.8 GB and 1.8 GB of weights)
    $placed = ['backend' => 'auto', 'devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']];
    $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, $placed),
          'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $placed)];
    for ($round = 0; $round < 3; $round++) foreach ($g as $n => $x) check(project_tokens($x, $prompt, 6) === $alone[$n], "round $round: $n gave other tokens");
    $x = $p->explain();
    echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
    check(str_contains($x, 'weights moved off a device 0 times'), "models were moved on and off:\n$x");
    check(preg_match("/'chat' \\(interactive, [^\\n]*\\): all of it \\([^)]*\\) on $gpu[0]/", $x) === 1, "the chat is not all on the card:\n$x");
    check(preg_match("/'batch' \\(background, [^\\n]*the rest \\([^)]*\\) on ggml-cpu:0[^\\n]*On ggml-cpu:0: about [^\\n]*Swapping: about [^\\n]*Chose ggml-cpu:0/", $x) === 1, "the background job is not on the CPU, with the numbers:\n$x");
    check($p->memory()['refused'] === 0, 'refused');
});
t('project: arranging weighs the costs per round: a model that runs once per round with a long prompt is swapped onto the card rather than run on the CPU, and explain() gives the numbers behind the choice (real models, step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => getenv('HOME') . '/models/qwen3-0.6b', 'encoder' => getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['encoder'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $row = []; for ($i = 0; $i <= 512; $i++) $row[] = ($i * 7 + 3) % 1000;
    $in = ['tokens' => next_token_batch($row)['tokens']];
    $want = project_flat(load($dirs['encoder'])->forward(512)->withBackend('ggml', ['device' => $gpu[0]])->compute($in, 'logits')[0]);
    $p = new Project([$gpu[0] => ['budget' => '3200M']]);   // either fits, not both
    $p->setRunsPerRound('chat', 30);      // a conversation's tokens
    $p->setRunsPerRound('encoder', 1);    // once per round, 512 tokens at a time
    $placed = ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']];
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, ['backend' => 'auto'] + $placed);
    $enc = $p->attach(load($dirs['encoder'])->forward(512)->withBackend('auto', $placed), 'encoder');
    $chatAlone = null;
    for ($round = 0; $round < 3; $round++) {
        $t = project_tokens($chat, [9707, 11, 1879], 30);
        $chatAlone ??= $t;
        check($t === $chatAlone, "round $round: the chat gave other tokens");
        $got = project_flat($enc->compute($in, 'logits')[0]);
        close($got, $want, 5e-2, "round $round: the encoder's logits");
    }
    $x = $p->explain();
    echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
    check(preg_match("/'encoder' \\(normal, 1 run per round \\(given\\)\\): [^\\n]*On ggml-cpu:0: about [^\\n]* more per round[^\\n]*Swapping: about [^\\n]*Chose swapping/", $x) === 1, "the encoder was not swapped, with the numbers:\n$x");
    check(str_contains($x, "moved 'chat'") && str_contains($x, "brought 'chat' back"), "the models were not swapped:\n$x");
});
t('project: models made for one device are arranged when the user allows it (load(..., devices: \'any\'), or new Project(movable: true)); without it they keep their device and explain() gives the hint (real models, step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => getenv('HOME') . '/models/qwen3-0.6b', 'batch' => getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $prompt = [9707, 11, 1879];
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $alone = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens(new Skein\models\Generator(load($d), 512, $opts), $prompt, 6);
    foreach (['per model', 'project-wide'] as $how) {
        $p = $how === 'project-wide' ? new Project([$gpu[0] => ['budget' => '3200M']], movable: true) : new Project([$gpu[0] => ['budget' => '3200M']]);
        $any = $how === 'project-wide' ? null : 'any';
        $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive', devices: $any), 512, $opts),
              'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background', devices: $any), 512, $opts)];
        for ($round = 0; $round < 3; $round++) foreach ($g as $n => $x) check(project_tokens($x, $prompt, 6) === $alone[$n], "$how, round $round: $n gave other tokens");
        $x = $p->explain();
        check(str_contains($x, 'weights moved off a device 0 times') && preg_match("/'batch' \\(background, [^\\n]*ggml-cpu:0/", $x) === 1, "$how: not arranged:\n$x");
        unset($g, $p);
    }
    // pinned (the default): they take turns on the card, and explain() says how to avoid it
    $p = new Project([$gpu[0] => ['budget' => '3200M']]);
    $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, $opts), 'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $opts)];
    for ($round = 0; $round < 3; $round++) foreach ($g as $x) project_tokens($x, $prompt, 6);
    check(str_contains($p->explain(), 'Each of them runs on one device; placed over several'), "no hint:\n" . $p->explain());
});

t('project: models loaded and released in a loop inside a project leave the device memory flat (step 9: the plans of a project\'s graphs go with them)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = getenv('HOME') . '/models/qwen2.5-0.5b';
    $smi = trim((string)@shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null'));
    if (!$gpu || !is_dir($dir) || !is_numeric($smi)) { echo "     (skipped: it needs ggml-cuda, nvidia-smi and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $used = fn() => (int)trim((string)shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0'));
    $p = new Project([$gpu[0] => ['budget' => '8G']]);
    $seen = [];
    for ($i = 0; $i < 6; $i++) {
        $g = new Skein\models\Generator($p->load($dir, 'model', 'normal'), 256, ['backend' => 'ggml', 'device' => $gpu[0]]);
        project_tokens($g, [1, 2, 3], 3);
        unset($g);
        gc_collect_cycles();
        $seen[] = $used();
    }
    check(max(array_slice($seen, 2)) - $seen[1] < 300, 'the device memory grew while models came and went (MiB): ' . json_encode($seen));
});

t('project: a project\'s own cache (step 9): its placements read and write their measurements there, two projects with other budgets keep plans of their own for one graph, and a model\'s tuning goes to the project\'s tune.json', function () {
    $dirs = [sys_get_temp_dir() . '/skein-proj-a-' . getmypid(), sys_get_temp_dir() . '/skein-proj-b-' . getmypid()];
    try {
        $row = []; for ($i = 0; $i <= 8; $i++) $row[] = ($i * 7 + 3) % 100;
        $in = ['tokens' => next_token_batch($row)['tokens']];
        // (a card with memory of its own: a budget on unified memory (Metal) is the CPU's budget too, and B's would leave it nothing)
        $devs = array_values(array_map(fn($d) => $d['name'], array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !$d['host_accessible'] && !str_starts_with($d['name'], 'ggml-rpc'))));
        $profile = getenv('SKEIN_PROFILE');
        if ($devs && in_array('ggml-cpu:0', project_ggml_devices(), true)) try {
            putenv('SKEIN_PROFILE=none');   // (the placement measures a device only when no profile describes it: then it learns, into the project's cache)
            $base = load(__DIR__ . '/data/llama-tiny')->forward(8);
            $pa = new Project(["ggml:$devs[0]" => ['budget' => '1G']], cache: $dirs[0]);
            $pb = new Project(["ggml:$devs[0]" => ['budget' => '1'], ], cache: $dirs[1]);   // (nothing fits there: all of it on the CPU)
            $ga = $pa->attach($base->withBackend('auto', ['devices' => ["ggml:$devs[0]", 'ggml:ggml-cpu:0']]), 'tiny');
            $gb = $pb->attach($base->withBackend('auto', ['devices' => ["ggml:$devs[0]", 'ggml:ggml-cpu:0']]), 'tiny');
            $ra = project_flat($ga->compute($in, 'logits')[0]);
            $rb = project_flat($gb->compute($in, 'logits')[0]);
            close($ra, $rb, 1e-3, 'the two projects compute the same');
            // each project placed it within its own budget: A gives it the card, B none of it (their plans are kept apart by their budgets)
            check(str_contains($pa->explain(), "'tiny' (normal, ") && preg_match("/'tiny' \\(normal, [^\\n]*: all of it \\([^)]*\\) on $devs[0]/", $pa->explain()) === 1, 'project A: ' . $pa->explain());
            check(preg_match("/'tiny' \\(normal, [^\\n]*: none on $devs[0]/", $pb->explain()) === 1, 'project B: ' . $pb->explain());
            $ga->compute($in, 'logits');
            check(preg_match("/: all of it \\([^)]*\\) on $devs[0]/", $pa->explain()) === 1, 'project A changed after B');
            check(str_contains((string)@file_get_contents("$dirs[0]/placement-learned.json"), "speed|ggml:$devs[0]|"), 'project A\'s measurements of the card are not in its cache: ' . json_encode(glob("$dirs[0]/*")));
        } finally {
            putenv($profile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$profile");
        }
        $p = new Project(cache: $dirs[0]);
        check($p->cacheDir() === $dirs[0] && is_dir($dirs[0]), 'cacheDir()');
        $m = $p->load(__DIR__ . '/data/llama-tiny', 'tiny');
        check($m->tuneFile() === "$dirs[0]/tune.json", 'tuneFile(): ' . var_export($m->tuneFile(), true));
        check(load(__DIR__ . '/data/llama-tiny')->tuneFile() === Skein\models\Tune::defaultFile(), 'outside a project: the default file');
    } finally {
        foreach ($dirs as $d) { array_map('unlink', glob("$d/*") ?: []); @rmdir($d); }
    }
});
t('project: graphs that are gone leave no weights on the GPU that a new one cannot get: a compile out of device memory frees the cached plans no graph uses (round 49: the plan cache kept every gone graph\'s weights, and the card ran out after a dozen models)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = getenv('HOME') . '/models/qwen2.5-0.5b';
    if (!$gpu || !is_dir($dir)) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $in = ['tokens' => next_token_batch([1, 2, 3, 4, 5])['tokens']];
    $want = null;
    for ($i = 0; $i < 16; $i++) {   // more models than a 24 GB card holds at once (1.84 GB of weights each)
        $g = load($dir)->forward(4)->withBackend('ggml', ['device' => $gpu[0]]);   // (a model loaded again: other tensors, its own plan)
        $got = project_flat($g->compute($in, 'logits')[0]);
        $want ??= $got;
        check($got === $want, "model $i: other logits");
        unset($g, $got);
    }
});
t('project: a placed graph is placed within the project\'s budgets (not checked after placement): its stages on the GPU fit the budget, and it computes what it computes unplaced', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = getenv('HOME') . '/models/qwen2.5-0.5b';
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dir)) { echo "     (skipped: it needs ggml-cuda, ggml-cpu and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $row = []; for ($i = 0; $i <= 64; $i++) $row[] = ($i * 7 + 3) % 100;
    $in = ['tokens' => next_token_batch($row)['tokens']];
    $base = load($dir)->forward(64);
    $want = project_flat($base->withBackend('ggml', ['device' => $gpu[0]])->compute($in, 'logits')[0]);
    foreach (['2G', '1500M'] as $budget) {
        $p = new Project([$gpu[0] => ['budget' => $budget]]);
        $g = $p->attach($base->withBackend('auto', ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']]), 'placed');
        $got = project_flat($g->compute($in, 'logits')[0]);
        $pl = $g->placement($in);
        $on = 0; $cpu = 0;
        foreach ($pl['stages'] as $s) {
            if ($s['target'] === "ggml:$gpu[0]") $on += $s['weights'] + $s['state'] + $s['activations'] + $s['workspace'];
            if ($s['target'] === 'ggml:ggml-cpu:0') $cpu += $s['weights'];
        }
        $cap = (int)(rtrim($budget, 'GM') * (str_ends_with($budget, 'G') ? 1 << 30 : 1 << 20));
        check($on > 0 && $on <= $cap && $cpu > 0, "budget $budget: the GPU stages hold $on bytes (the CPU $cpu of weights)");
        $n = intdiv(count($want), 65);   // greedy tokens: the same, or a near tie (the CPU's products round differently from the GPU's)
        foreach (array_chunk($got, $n) as $k => $r) {
            $w = array_slice($want, $k * $n, $n);
            $t = array_search(max($r), $r);
            check($w[$t] >= max($w) - 1e-2, "budget $budget: row $k picks token $t, unplaced " . array_search(max($w), $w) . ' by more than a near tie');
        }
        close($got, $want, 5e-2, "budget $budget: logits");
        check($p->memory()['refused'] === 0, "budget $budget: refused");
    }
});

t('project: eviction writes weights with nowhere else to go to the spill directory (host memory full under the overflow device\'s budget), and brings them back from there (every ggml GPU; on unified memory, where keeping weights in host memory frees nothing, without the overflow budget)', function () {
    $devs = array_values(array_filter(project_ggml_devices(), fn($d) => !str_starts_with($d, 'ggml-cpu')));
    if (!$devs) { echo "     (skipped: no ggml GPU)\n"; return; }
    $dir = sys_get_temp_dir() . '/skein-spill-test-' . getmypid();
    @mkdir($dir);
    try {
        foreach ($devs as $dev) {
            $opts = ['backend' => 'ggml', 'device' => $dev];
            $alone = project_tokens(new Skein\models\Generator(load(__DIR__ . '/data/qwen3_5-tiny'), 32, $opts), [5, 17, 3], 6);
            // (on unified memory the device's memory is host memory: a budget for 'cpu' would be the device's too; with a spill directory
            // what is not dropped goes there, keeping it in host memory frees nothing)
            $p = str_contains($dev, 'metal') ? new Project(spill: $dir) : new Project(['cpu' => ['budget' => '1K', 'role' => 'overflow']], spill: $dir);
            $a = project_tiny($p, 'qwen3_5-tiny', 'background', $opts);
            $b = project_tiny($p, 'llama-tiny', 'normal', $opts);
            project_tokens($a, [5, 17, 3], 6); project_tokens($b, [5, 17, 3], 6);
            $ha = project_held($p, 'qwen3_5-tiny', "ggml:$dev"); $hb = project_held($p, 'llama-tiny', "ggml:$dev");
            $p->setBudget($dev, (string)(max($ha, $hb) + (min($ha, $hb) >> 2)));
            project_tokens($b, [5, 17, 3], 6);   // qwen3_5-tiny goes: its transformed weights cannot stay in 1 KB of host memory
            check(str_contains($p->explain(), 'written to the spill directory'), "$dev: nothing spilled:\n" . $p->explain());
            check(project_tokens($a, [5, 17, 3], 6) === $alone, "$dev: other tokens after the spill directory");
            check(glob("$dir/skein-spill-*") === [], "$dev: spill files left: " . json_encode(glob("$dir/*")));
        }
    } finally {
        array_map('unlink', glob("$dir/*")); @rmdir($dir);
    }
});
