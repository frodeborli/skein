<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project};
use function Skein\models\load;
use function Skein\text\next_token_batch;
use Skein\{Cast, Concat, Cos, LayerNorm, MatMul, Maximum, Mean, Permute, Reshape, Silu, Sin, Slice, Sqrt, Take, Tanh};
use Skein\nn\functional\{Affine, AvgPool2d, Conv2d, GroupNorm, TransformerBlock, UpsampleNearest2d};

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

/** a project that runs on one target, under the tests' prefer 'accuracy' */
function project_on(string $backend, ?string $device): Project
{
    return new Project(prefer: 'accuracy', backend: $backend, options: $device === null ? [] : ['device' => $device]);
}

/** the project of the tests that measure prefer 'speed' (real models: budgets, eviction and arrangement; see the note below) */
function project_speed(): Project
{
    static $p;
    return $p ??= new Project(prefer: 'speed');
}

/** a forward pass of a tiny model, and its inputs (it runs in a project_on() of its target) */
function project_forward(string $name, int $n = 8): array
{
    $row = []; for ($i = 0; $i <= $n; $i++) $row[] = ($i * 7 + 3) % 100;
    return [load(__DIR__ . "/data/$name")->forward($n), ['tokens' => next_token_batch($row)['tokens']]];
}

t('project: memory() splits each device of a plan into weights, state and working memory, adding up to what the backend reports (every device; a placed graph against its placement estimate)', function () {
    $targets = [['reference', null]];
    foreach (project_ggml_devices() as $d) $targets[] = ['ggml', $d];
    foreach ($targets as [$be, $dev]) {
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            [$g, $in] = project_forward($name);
            $pb = project_on($be, $dev);
            $pb->compute($g, $in);
            $mem = $pb->memory($g);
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
        $m = load(__DIR__ . '/data/llama-tiny', project: P());
        $gen = new Skein\models\Generator($m, 32, ['backend' => 'ggml', 'device' => $gpu[0]]);
        foreach ([5, 17, 3] as $tok) $gen->step($tok);
        $p = P()->memory();
        $seen = false;
        foreach ($p['graphs'] as $h) foreach ($h['memory'] as $t => $x) if ($t === "ggml:$gpu[0]" && $x['state'] > 0) $seen = true;
        check($seen, 'the Generator\'s KV cache is not counted as state on ' . $gpu[0] . ': ' . json_encode($p['graphs']));
    }
    // placed over a GPU and the CPU: per device the placement's estimate next to the compiled stages' own numbers
    if ($gpu && in_array('ggml-cpu:0', project_ggml_devices(), true)) {
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $name) {
            $row = []; for ($i = 0; $i <= 32; $i++) $row[] = ($i * 7 + 3) % 100;
            $g = load(__DIR__ . "/data/$name")->forward(32);
            $pb = new Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']]);
            $in = ['tokens' => next_token_batch($row)['tokens']];
            $pb->compute($g, $in);
            $pl = $pb->placement($g, $in);
            $mem = $pb->memory($g);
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

t('project: a graph computes in any project; one added with a name and rank gives the same results and is listed with its runs', function () {
    $dev = project_ggml_devices()[0] ?? null;
    [$g, $in] = project_forward('llama-tiny');
    $on = fn() => $dev ? project_on('ggml', $dev) : project_on('reference', null);
    $a = project_flat($on()->compute($g, $in, 'logits')[0]);
    $p = $on();
    $p->add($g, name: 'tiny', rank: 'interactive');
    $b = project_flat($p->compute($g, $in, 'logits')[0]);
    check($a === $b, 'the added graph computed other values');
    $p->compute($g, $in);
    $m = $p->memory();
    check(count($m['graphs']) === 1 && $m['graphs'][0]['name'] === 'tiny' && $m['graphs'][0]['rank'] === 'interactive' && $m['graphs'][0]['runs'] === 2 && $m['graphs'][0]['running'] === 0, json_encode($m['graphs']));
    check($m['leases'] === 2 && $m['refused'] === 0, json_encode($m));
    $d = $g->withMetadata(['x' => '1']);   // a derived graph is a recipe of its own: listed while it lives
    $p->compute($d, $in);
    check(count($p->memory()['graphs']) === 2, 'a derived graph is not listed');
    unset($d);
    check(count($p->memory()['graphs']) === 1, 'a derived graph that is gone is still listed');
    unset($g);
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
                $g = load(__DIR__ . "/data/$name", $dt)->forward(8);
                $pb = project_on('ggml', $dev);
                $in = ['tokens' => next_token_batch($row)['tokens']];
                $want = project_flat($pb->compute($g, $in, 'logits')[0]);
                foreach (['host', 'drop', 'host', 'device', 'drop'] as $where) {
                    $pb->reside($g, $where);
                    $m = array_values($pb->memory($g))[0];
                    if ($where !== 'device' && !($where === 'host' && str_starts_with($dev, 'ggml-cpu'))) check(!$m['resident'] || $m['weights'] === 0, "$name {$dt->name} on $dev after reside('$where'): still resident " . json_encode($m));
                    $got = project_flat($pb->compute($g, $in, 'logits')[0]);
                    check($got === $want, "$name {$dt->name} on $dev: other results after reside('$where')");
                    check(array_values($pb->memory($g))[0]['resident'], "$name {$dt->name} on $dev: the run did not bring the weights back");
                }
                // round 49: 'drop' leaves nothing in host memory for weights that are the file's tensors as they are (round 48 kept a copy: the plan
                // looked for the captured tensors after compile, when it no longer has them); 'host' keeps them all
                if ($dt === DType::Float32 && !str_starts_with($dev, 'ggml-cpu')) {
                    $pb->reside($g, 'drop');
                    $m = array_values($pb->memory($g))[0];
                    check($m['kept_in_host'] <= 0.05 * $m['weights'], "$name on $dev: reside('drop') kept {$m['kept_in_host']} of {$m['weights']} bytes in host memory");   // (only weights transformed on upload)
                    $pb->reside($g, 'device');
                    $pb->reside($g, 'host');
                    $m = array_values($pb->memory($g))[0];
                    check($m['kept_in_host'] >= $m['weights'] * 0.9, "$name on $dev: reside('host') kept only {$m['kept_in_host']} of {$m['weights']} bytes");
                    $pb->reside($g, 'spill');
                    check(array_values($pb->memory($g))[0]['kept_in_host'] === 0, "$name on $dev: reside('spill') kept bytes in host memory");
                    check(project_flat($pb->compute($g, $in, 'logits')[0]) === $want, "$name on $dev: other results after the spill directory");
                }
            }
        }
        // a model's graphs share weights: moving them through one graph moves them for the Generator too; its tokens stay the same
        $m = load(__DIR__ . '/data/llama-tiny', project: P());
        $gen = new Skein\models\Generator($m, 32, ['backend' => 'ggml', 'device' => $dev]);
        $a = iterator_to_array($gen->generate([5, 17, 3], 6), false);
        $gen->reset();
        $m->project()->reside($gen->graph(), 'drop');
        $b = iterator_to_array($gen->generate([5, 17, 3], 6), false);
        check($a === $b, "llama-tiny on $dev: tokens " . json_encode($b) . ' after the weights were dropped, ' . json_encode($a) . ' before');
    }
    try { $pb->reside($g, 'moon'); check(false, 'a bad place was taken'); } catch (ValueError $e) { check(str_contains($e->getMessage(), "'moon'"), $e->getMessage()); }
});

t('project: weights one graph shares with another that also has its own: moved off through either graph and back, in any order, the results stay bit-identical (every ggml device)', function () {
    $devs = project_ggml_devices();
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    $rng = new Skein\train\Rng(seed: 7);
    [$w1] = Skein\nn\init\linear_weights(64, 64, $rng, bias: false);
    [$w2] = Skein\nn\init\linear_weights(64, 32, $rng, bias: false);
    $x = new Skein\Input('x', DType::Float32, [4, 64]);
    $h = new MatMul($x, new Permute($w1, [1, 0]));
    $xv = Skein\nn\init\uniform([4, 64], $rng, -1.0, 1.0);
    foreach ($devs as $dev) {
        $pb = project_on('ggml', $dev);
        $g1 = new Graph(['y' => $h]);
        $g2 = new Graph(['y' => new MatMul($h, new Permute($w2, [1, 0]))]);   // w1 shared with g1, w2 its own
        $want1 = project_flat($pb->compute($g1, ['x' => $xv])[0]);
        $want2 = project_flat($pb->compute($g2, ['x' => $xv])[0]);
        foreach ([['g2', 'host', 'g1'], ['g2', 'drop', 'g2'], ['g1', 'host', 'g2'], ['g1', 'drop', 'g1'], ['g2', 'host', 'g2']] as [$via, $where, $first]) {
            $pb->reside($via === 'g1' ? $g1 : $g2, $where);
            $order = $first === 'g1' ? [$g1, $g2] : [$g2, $g1];
            foreach ($order as $g) {
                $got = project_flat($pb->compute($g, ['x' => $xv])[0]);
                check($got === ($g === $g1 ? $want1 : $want2), "$dev: other results after reside('$where') through $via, $first run first");
            }
        }
        unset($g1);   // the maker of the shared weights goes while they are away: the other graph still runs
        $pb->reside($g2, 'drop');
        check(project_flat($pb->compute($g2, ['x' => $xv])[0]) === $want2, "$dev: the shared weights' maker released while they were away");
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

/* (compiler 4) why two generations of one model differ: at the first differing token, each side's top-2 logits and their margin, with the
 * prompt and the common tokens before it fed again (greedy tokens of BFloat16 on two devices agree only away from near-ties) */
function project_token_diff(Skein\models\Generator $a, Skein\models\Generator $b, array $prompt, array $ta, array $tb): string
{
    $k = 0;
    while ($k < min(count($ta), count($tb)) && $ta[$k] === $tb[$k]) $k++;
    $top2 = function (Skein\models\Generator $g) use ($prompt, $ta, $k): string {
        $g->reset();
        $feed = array_merge($prompt, array_slice($ta, 0, $k));
        foreach (array_slice($feed, 0, -1) as $t) $g->step($t);
        $g->step(end($feed), true);
        $l = $g->logits()->jsonSerialize()[0];
        arsort($l);
        $best = array_slice($l, 0, 2, true);
        [$i1, $i2] = array_keys($best);
        return sprintf('%d (%.4f) over %d (%.4f), margin %.4f', $i1, $best[$i1], $i2, $best[$i2], $best[$i1] - $best[$i2]);
    };
    return sprintf("tokens %s against %s alone; at token %d: %s; alone: %s", json_encode($ta), json_encode($tb), $k, $top2($a), $top2($b));
}

/* The tests of real language models about a project's budgets, eviction and arrangement (marked project_speed) run at prefer 'speed': they were
 * fitted to the models' memory at products of 'medium'. At 'accuracy' a Float32 model's products on ggml-cuda are 'highest', emulated since
 * round 59 (3xTF32: before, TF32), and a 0.6B model's tied head alone splits into 1.8 GB of temporaries: a model no longer fits these budgets. */

/** the directory of the real models some tests use (smollm2-135m, qwen2.5-0.5b, qwen3-0.6b as Hugging Face folders): $SKEIN_MODELS, else ~/models */
function project_models(): string
{
    return rtrim(getenv('SKEIN_MODELS') ?: getenv('HOME') . '/models', '/');
}

function project_held(Project $p, string $name, string $target, bool $stays = false): int
{
    $mem = 0;   // ($stays: only what stays between runs, weights and state: a budget is checked against that, a run's working memory may go over it while the run lasts)
    foreach ($p->memory()['graphs'] as $h) if ($h['name'] === $name) foreach ($h['memory'] as $t => $x) if ($t === $target) $mem = max($mem, $x['weights'] + ($stays ? 0 : $x['working']) + $x['state']);
    return $mem;
}

/** explain()'s claims agree with its events and with what each model holds (round 54: the SD VAE's line said it was swapped onto the card while
 * nothing was ever moved): the count in the first line is the moves in Events; a model arranged to be swapped says what came of it, as Events
 * have it (models moved off for it, or nothing); a model given "all of it" on a device holds memory there, unless the line says its placement
 * put it elsewhere */
function explain_consistent(Project $p, string $x, string $what = ''): void
{
    preg_match('/weights moved off a device (\d+) times?/', $x, $m);
    $ev = substr($x, (int)strpos($x, "\nEvents\n"));
    check(isset($m[1]) && (int)$m[1] === preg_match_all("/moved '[^']+' \\([^)]*\\) off [^\\n]* of weights/", $ev), "$what: the count of moves is not what Events list:\n$x");
    foreach (explode("\n", $x) as $line) {
        if (!preg_match("/^  '([^']+)' \\([a-z]+, [^:]*\\): (.*)$/", $line, $l)) continue;
        [, $name, $why] = $l;
        $made = preg_match_all("/to make room for '" . preg_quote($name, '/') . "'/", $ev);
        if (str_contains($why, 'Chose swapping')) {
            if (preg_match('/So far models were moved off (\d+) times?/', $why, $n)) check((int)$n[1] === $made, "$what: '$name' says $n[1] moves for it, Events have $made:\n$x");
            elseif (str_contains($why, 'So far nothing was moved for it')) check($made === 0, "$what: '$name' says nothing was moved for it, Events have $made:\n$x");
            else check(!preg_match("/^  '" . preg_quote($name, '/') . "' \\([a-z]+, [a-z]+, [1-9]/m", $x), "$what: '$name' is swapped and has run, but its line does not say what came of it:\n$x");
        }
        if (preg_match('/^all of it \\([^)]*\\) on ([^;\\s(]+)/', $why, $d) && !str_contains($why, 'its placement put it on')) {
            $held = 0;
            foreach ($p->memory()['graphs'] as $h) if ($h['name'] === $name) foreach ($h['memory'] as $t => $mm) if (str_ends_with($t, $d[1])) $held = max($held, $mm['weights'] + $mm['working'] + $mm['state']);
            check($held > 0, "$what: '$name' was given all of it on $d[1] and holds nothing there:\n$x");
        }
    }
}

t('project: eviction on every ggml device: two models that do not fit a budget together both run, alternating, with the tokens they give alone; on host memory (the CPU, Apple\'s unified memory) only weights read again from their files leave memory, and explain() says so', function () {
    $devs = project_ggml_devices();
    if (!$devs) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ($devs as $dev) {
        $opts = ['backend' => 'ggml', 'device' => $dev];
        $alone = [];
        foreach (['llama-tiny', 'qwen3_5-tiny'] as $n) $alone[$n] = project_tokens(new Skein\models\Generator(load(__DIR__ . "/data/$n", project: P()), 32, $opts), [5, 17, 3], 6);
        $p = new Project(prefer: 'accuracy');
        $a = project_tiny($p, 'llama-tiny', 'normal', $opts);
        $b = project_tiny($p, 'qwen3_5-tiny', 'background', $opts);
        project_tokens($a, [5, 17, 3], 6);
        project_tokens($b, [5, 17, 3], 6);
        $target = "ggml:$dev";
        $ha = project_held($p, 'llama-tiny', $target, true); $hb = project_held($p, 'qwen3_5-tiny', $target, true);
        // one at a time, not both: a quarter of the smaller one short of the two. (Not the larger one and a quarter: what a model holds is its
        // last plan's, the decode step's; since round 83 its one row is exact as it is, without the three products and temporaries of the
        // prefill at 'accuracy', so the prefill needs more than the model holds after decoding)
        $p->setBudget($dev, (string)($ha + $hb - (min($ha, $hb) >> 2)));
        foreach ([1, 2, 3] as $round) {
            check(project_tokens($a, [5, 17, 3], 6) === $alone['llama-tiny'], "llama-tiny on $dev, round $round: other tokens");
            check(project_tokens($b, [5, 17, 3], 6) === $alone['qwen3_5-tiny'], "qwen3_5-tiny on $dev, round $round: other tokens");
        }
        $x = $p->explain();
        explain_consistent($p, $x, __LINE__ . '');
        check(substr_count($x, "moved 'llama-tiny'") >= 2 && substr_count($x, "moved 'qwen3_5-tiny'") >= 2 && str_contains($x, "brought 'llama-tiny' back"), "$dev: the moves are not in explain():\n$x");
        if (str_starts_with($dev, 'ggml-cpu') || str_contains($dev, 'metal')) check(str_contains($x, 'frees nothing here') && str_contains($x, 'This device shares host memory'), "$dev: explain() does not say what host memory means:\n$x");
        check(!str_contains($x, 'from the spill directory'), "$dev: a restore names the spill directory, which the project does not have (round 49: rounding was counted as spilled):\n$x");
        check($p->memory()['refused'] === 0, "$dev: a run was refused");
    }
});

t('project: eviction order: an idle background model\'s weights go before an idle normal one\'s, even when it ran more recently (real models)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $H = project_models();
    $dirs = ['smollm2' => "$H/smollm2-135m", 'qwen2.5' => "$H/qwen2.5-0.5b", 'qwen3' => "$H/qwen3-0.6b"];
    if (!$gpu || array_filter($dirs, fn($d) => !is_dir($d))) { echo "     (skipped: it needs ggml-cuda and ~/models/smollm2-135m, qwen2.5-0.5b, qwen3-0.6b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $p = new Project(prefer: 'speed');
    $g = [];
    foreach (['qwen2.5' => 'normal', 'smollm2' => 'background', 'qwen3' => 'interactive'] as $n => $r) $g[$n] = new Skein\models\Generator($p->load($dirs[$n], $n, $r), 64, $opts);
    $want = [];
    foreach ($g as $n => $x) $want[$n] = project_tokens($x, [9707, 11, 1879], 3);   // no budget yet: all three on the card
    $h = []; foreach ($g as $n => $_) $h[$n] = project_held($p, $n, "ggml:$gpu[0]", true);
    $p->setBudget($gpu[0], (string)($h['qwen2.5'] + $h['qwen3'] + ($h['smollm2'] >> 1)));   // two of them, not three
    $p->reside($g['smollm2']->graph(), 'drop'); $p->reside($g['qwen3']->graph(), 'drop');           // qwen3 off; then: qwen2.5 runs, smollm2 runs (most recent)
    check(project_tokens($g['qwen2.5'], [9707, 11, 1879], 3) === $want['qwen2.5'], 'qwen2.5 tokens');
    check(project_tokens($g['smollm2'], [9707, 11, 1879], 3) === $want['smollm2'], 'smollm2 tokens');
    check(project_tokens($g['qwen3'], [9707, 11, 1879], 3) === $want['qwen3'], 'qwen3 tokens');   // room for it: one of the two goes
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
    check(str_contains($x, "moved 'smollm2' (background, idle) off") && !str_contains($x, "moved 'qwen2.5'"), "the normal model moved, or the background one did not:\n$x");
    $res = [];
    foreach ($p->memory()['graphs'] as $e) foreach ($e['memory'] as $t => $m) if ($t === "ggml:$gpu[0]" && $m['weights'] > 0) $res[$e['name']] = $m['resident'];   // (a Generator's reset graph has no weights)
    check($res['qwen2.5'] && $res['qwen3'] && !$res['smollm2'], json_encode($res));
});

t('project: two real models over a budget on one GPU take turns: each run moves the other off, tokens identical to running alone; explain() says what moved, when, why and what bringing it back costs', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['qwen3' => project_models() . '/qwen3-0.6b', 'qwen2.5' => project_models() . '/qwen2.5-0.5b'];
    if (!$gpu || !is_dir($dirs['qwen3']) || !is_dir($dirs['qwen2.5'])) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen3-0.6b, ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $prompt = [9707, 11, 1879];
    $alone = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens(new Skein\models\Generator(load($d, project: project_speed()), 64, $opts), $prompt, 4);
    $p = new Project([$gpu[0] => ['budget' => '3200M']], prefer: 'speed');   // either fits, not both (2.8 GB and 1.8 GB of weights)
    $a = new Skein\models\Generator($p->load($dirs['qwen3'], 'qwen3', 'interactive'), 64, $opts);
    $b = new Skein\models\Generator($p->load($dirs['qwen2.5'], 'qwen2.5', 'background'), 64, $opts);
    foreach ([1, 2, 3] as $round) {
        check(project_tokens($a, $prompt, 4) === $alone['qwen3'], "qwen3, round $round: other tokens");
        check(project_tokens($b, $prompt, 4) === $alone['qwen2.5'], "qwen2.5, round $round: other tokens");
    }
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
    echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
    check(preg_match_all("/moved '(qwen3|qwen2\.5)' \((interactive|background), idle\) off $gpu[0]: .* of weights, dropped \(read again from its file\), in .*, to make room for '(qwen3|qwen2\.5)'/", $x) >= 5, "five moves expected:\n$x");
    check(str_contains($x, 'Bringing it back: about') && str_contains($x, "brought 'qwen3' back to $gpu[0]") && str_contains($x, 'from host memory or their files:'), "restore costs missing:\n$x");
    check($p->memory()['refused'] === 0, 'a run was refused');
});

t('project: priorities: while an interactive model generates, its runs go before a background job\'s (with a hold window: no background run between two of its runs); the background job goes on after (fibers; the order of turns, not the clock)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => project_models() . '/smollm2-135m', 'batch' => project_models() . '/qwen2.5-0.5b'];
    if (!$gpu || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda and ~/models/smollm2-135m, ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $chatAlone = project_tokens(new Skein\models\Generator(load($dirs['chat'], project: P()), 128, $opts), [1, 2, 3], 40);
    $p = new Project(prefer: 'accuracy');
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 128, $opts);
    $batch = new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $opts);
    project_tokens($chat, [1, 2, 3], 4); project_tokens($batch, [1, 2, 3], 4);   // (compiled, timed: the runs go asynchronously from here)
    // The automatic hold window (twice the chat's usual gap, at most 50 ms) depends on how fast the machine gets to the chat's next run; an
    // explicit one keeps the device for the chat between its runs whatever the machine's speed, so the order of turns is fixed
    $p->setHoldWindow(1.0);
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
    // between the chat's first and last token no background run gets the device (one that was in flight when the chat asked may report its
    // token late: at most one)
    $between = count(array_filter($t, fn($x) => $x > $chatT[0] && $x < $end));
    check($between <= 1, "$between background tokens came between the chat's first and last token");
    check($res['batch'] === true && count($t) === 300 && count(array_filter($t, fn($x) => $x > $end)) > 0, 'the background job did not go on after the chat: ' . count($t) . ' tokens');
});

t('project: waiting: a run that waits longer than the lease timeout is refused, naming who holds the device; with timeout 0 at once; a waiting fiber that is cancelled leaves the queue (the order of turns fixed by an explicit hold window, not by the machine\'s speed)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['a' => project_models() . '/qwen2.5-0.5b', 'b' => project_models() . '/smollm2-135m'];
    if (!$gpu || !is_dir($dirs['a']) || !is_dir($dirs['b'])) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen2.5-0.5b, ~/models/smollm2-135m)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $long = array_map(fn($i) => 100 + $i % 1000, range(1, 1500));
    // (a Generator in a project keeps its token and position in host memory and zeroes its states with a run of the project: a write to the
    // device would wait, blocking every fiber, for the run in flight there)
    $late = fn(Project $p) => new Skein\models\Generator($p->load($dirs['b'], 'late', 'background'), 64, $opts);
    // The busy model's prompt is several runs. Without a hold window, a late run that asks between two of them (when the machine is slow to
    // get to the next) would take the device and the busy model would be the one refused. The hold window keeps the device for the busy model
    // between its runs, so the late run is refused whatever the machine's speed: it is set after both are warmed up, 'busy' last (the device
    // is kept for the model that ran there last).
    foreach ([0.001, 0.0] as $timeout) {
        $p = new Project(leaseTimeout: $timeout, prefer: 'accuracy');
        $b = $late($p);
        $a = new Skein\models\Generator($p->load($dirs['a'], 'busy', 'background'), 2048, $opts);
        project_tokens($b, [1, 2, 3], 3); project_tokens($a, $long, 2);   // (compiled and timed: asynchronous from here)
        $p->setHoldWindow(30.0);
        check($p->holdWindow() === 30.0, 'holdWindow()');
        $err = null;
        [$got] = run_fibers([
            'a' => fn() => project_tokens($a, $long, 2),
            'b' => function () use ($b, &$err) {
                try { return project_tokens($b, [1, 2, 3], 3); } catch (Skein\DoesNotFitException $e) { $err = $e; return null; }
            },
        ]);
        check($err !== null, "timeout $timeout: the late run was not refused: " . $p->explain());
        check(count($got['a'] ?? []) === 2, "timeout $timeout: the busy model's run did not finish");
        $m = $err->getMessage();
        $want = $timeout > 0 ? "'late' (background) waited " : "'late' (background) could not get its turn";
        check(str_contains($m, $want) && str_contains($m, "'busy' (background, "), "timeout $timeout: $m");
        if ($timeout > 0) echo "     (the message: $m)\n";
        check($err->breakdown['graph'] === 'late' && isset($err->breakdown['held']), json_encode($err->breakdown));
    }
    // a waiting fiber that is cancelled (the waiter throws): its run leaves the queue, the others go on
    $p = new Project(prefer: 'accuracy');
    $a = new Skein\models\Generator($p->load($dirs['a'], 'busy', 'background'), 2048, $opts);
    $b = $late($p);
    project_tokens($b, [1, 2, 3], 3);
    $want = project_tokens($a, $long, 2);
    $p->setHoldWindow(30.0);   // (the device is kept for 'busy', which ran last)
    $prev = Skein\waiter();
    Skein\setup_async(fn($s) => Fiber::suspend($s));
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
        $prev === null ? Skein\reset_async() : Skein\setup_async(\Closure::fromCallable($prev));
    }
});

t('project: dynamic batching and slot pools in a project: a Generator with slots serves sequences from fibers as coalesced runs (one lease each), with the tokens it gives outside a project', function () {
    $dev = array_values(array_filter(project_ggml_devices(), fn($d) => !str_starts_with($d, 'ggml-cpu')))[0] ?? (project_ggml_devices()[0] ?? null);
    if (!$dev) { echo "     (skipped: no ggml backend)\n"; return; }
    $opts = ['backend' => 'ggml', 'device' => $dev];
    $prompts = [[5, 17, 3], [9, 2], [4, 4, 8, 1], [7, 7], [3, 1, 4, 1, 5]];
    $run = function (?Project $p) use ($opts, $prompts) {
        $more = ['slots' => 3, 'settings' => ['prefer' => 'speed']];   // (dynamic batching: not under the tests' prefer 'accuracy', which is deterministic)
        $m = $p ? $p->load(__DIR__ . '/data/llama-tiny', 'pool', options: $more) : load(__DIR__ . '/data/llama-tiny', project: P(), slots: 3, settings: ['prefer' => 'speed']);
        $g = new Skein\models\Generator($m, 32, $opts);
        [$res] = run_fibers(array_map(fn($k) => fn() => iterator_to_array($g->generate($prompts[$k], 6), false), array_keys($prompts)));
        $st = $g->stats();
        foreach (['passes', 'rows'] as $k) $st['batching'][$k] += ($st['pieces']['batching'][$k] ?? 0) + ($st['flat'][$k] ?? 0);   // (compiler round 4, item 0: prompt pieces run, and lease, on the padded graph; compiler 4, item 1+4: the flat batch's passes)
        if (isset($st['flat'])) { $st['batching']['coalesced_calls'] += $st['flat']['rows']; $st['batching']['coalesced_runs'] += $st['flat']['passes']; }   // (its passes coalesce the sequences)
        return [$res, $st['batching']];
    };
    [$want] = $run(null);
    $p = new Project([$dev => ['budget' => '2G']], prefer: 'accuracy');
    [$got, $st] = $run($p);
    check($got === $want, 'other tokens in the project: ' . json_encode($got) . ' want ' . json_encode($want));
    check($st['coalesced_calls'] > $st['coalesced_runs'], 'not coalesced: ' . json_encode($st));
    $leases = $p->memory()['leases'];
    // a lease per run, not per call (round 96: a sequence alone runs its steps queued on the device, each a run of one call with its lease)
    check($leases <= $st['passes'] && $leases < $st['rows'], "a lease per call ($leases leases, {$st['rows']} calls in {$st['passes']} runs, {$st['coalesced_calls']} of them in {$st['coalesced_runs']} coalesced runs), not per run");
});

t('project: a long interactive conversation pushes an idle background job\'s KV cache off the card to host memory (after its weights), and the job\'s tokens are unchanged when it goes on (real models, step 7)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['batch' => project_models() . '/qwen2.5-0.5b', 'chat' => project_models() . '/qwen3-0.6b'];
    if (!$gpu || !is_dir($dirs['batch']) || !is_dir($dirs['chat'])) { echo "     (skipped: it needs ggml-cuda, ~/models/qwen2.5-0.5b and ~/models/qwen3-0.6b)\n"; return; }
    ini_set('memory_limit', '-1');
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $prompt = [9707, 11, 1879, 374, 264];
    $alone = iterator_to_array((new Skein\models\Generator(load($dirs['batch'], project: P()), 4096, $opts))->generate($prompt, 12), false);
    $p = new Project(prefer: 'accuracy');
    $batch = new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 4096, $opts);
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 8192, $opts + ['prefillChunk' => 64]);
    $long = array_map(fn($i) => 100 + $i % 500, range(1, 600));
    $job = $batch->generate($prompt, 12);
    $got = [];
    foreach ($job as $t) { $got[] = $t; if (count($got) === 5) break; }   // the job is half way: its KV cache holds 9 positions
    project_tokens($chat, $long, 20);
    $max = fn(string $n, string $k) => max(array_merge([0], ...array_map(fn($h) => $h['name'] === $n ? array_column($h['memory'], $k) : [], $p->memory()['graphs'])));
    // room for the chat alone and half the job's state: its weights go first, then its state
    $p->setBudget($gpu[0], (string)($max('chat', 'weights') + $max('chat', 'state') + intdiv($max('batch', 'state'), 2)));
    project_tokens($chat, $long, 20);   // the conversation goes on
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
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
        $want = project_flat(Skein\internal\reference()->compute($m->forward(8), $in(8))[0]);
        $pb = project_on('ggml', $dev);
        $g4 = $m->forward(4);
        $pb->compute($g4, $in(4));
        foreach (['host', 'drop'] as $where) {
            $pb->reside($g4, $where);
            $g8 = $m->forward(8);   // (a new plan of the same weights)
            $got = project_flat($pb->compute($g8, $in(8))[0]);
            check(count($got) > 0, "$dev $where: no result");
            close($got, $want, 1e-3, "$dev $where");
            unset($g8);
        }
    }
});
t('project: two real models placed over the 3090 and the CPU, over the card\'s budget together, are arranged instead of swapped: the interactive one on the card, the background one mostly on the CPU; nothing moves between turns, tokens as alone; explain() says why (step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => project_models() . '/qwen3-0.6b', 'batch' => project_models() . '/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $prompt = [9707, 11, 1879];
    $alone = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens(new Skein\models\Generator(load($d, project: P()), 512, ['backend' => 'ggml', 'device' => $gpu[0]]), $prompt, 6);
    // (round 99) a choice that does not depend on the machine's load: on a loaded machine (load 34 to 45 from other work) the CPU runs
    // measured 30 times their quiet time and the arrangement rightly chose swapping. So the arrangement decides by the estimates alone
    // (SKEIN_ARRANGE_MEASURED=0), from a fixed device profile in the project's own cache (a quiet host's: the 3090 of the quick profile; the
    // CPU at 60 GB/s, which puts the estimate of the background model's runs there at 116 ms, where its quiet runs measured 99 ms); the
    // window it counts runs in is the project's last 256 leases (not 30 s), so a slow machine no longer drops the early ones either
    $cache = project_fixed_profile($gpu[0]);
    // (widen round 3) $SKEIN_PROFILE, where set (a runner's SKEIN_PROFILE=none, a profile of its own), comes before a project's own cache: it
    // made the arrangement use other numbers than these and the test's outcome depend on the runner's environment. Unset for this test.
    $envProfile = getenv('SKEIN_PROFILE');
    putenv('SKEIN_PROFILE');
    $p = new Project([$gpu[0] => ['budget' => '3200M'], 'ggml:ggml-cpu:0'], prefer: 'accuracy', cache: $cache);   // either fits, not both (2.8 GB and 1.8 GB of weights)
    $placed = ['backend' => 'auto', 'devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']];
    putenv('SKEIN_ARRANGE_MEASURED=0');
    try {
        $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, $placed),
              'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $placed)];
        // what the arrangement guards, counted from memory() and not read off explain()'s wording (which says "all of it", "3.11 GB of it ... 76 MB in host
        // memory" or "up to 3.12 GB ... the rest (73 MB) on ggml-cpu:0" for the same arrangement: the chat's estimate is within 100 MB of its budget, and what
        // the estimate says moves by that between runs): the chat's weights on the card, the batch's on the CPU, both resident after every round (a swap
        // leaves the one that ran first moved off), and the bytes where they were after the first round
        $where = function () use ($p, $gpu): array {
            $w = [];
            foreach ($p->memory()['graphs'] as $h) foreach ($h['memory'] as $dev => $m) {
                $w[$h['name']][$dev]['bytes'] = ($w[$h['name']][$dev]['bytes'] ?? 0) + $m['weights'] + $m['state'];
                $w[$h['name']][$dev]['resident'] = ($w[$h['name']][$dev]['resident'] ?? true) && (!$m['weights'] || $m['resident']);
            }
            return $w;
        };
        $card = "ggml:$gpu[0]"; $cpu = 'ggml:ggml-cpu:0'; $first = null;
        for ($round = 0; $round < 3; $round++) {
            foreach ($g as $n => $x) check(project_tokens($x, $prompt, 6) === $alone[$n], "round $round: $n gave other tokens");
            $w = $where();
            foreach ($w as $n => $devs) foreach ($devs as $dev => $d) check($d['resident'], "round $round: '$n' was moved off $dev: " . json_encode($w));
            $chat = $w['chat'][$card]['bytes'] ?? 0; $chatCpu = $w['chat'][$cpu]['bytes'] ?? 0; $batch = $w['batch'][$card]['bytes'] ?? 0; $batchCpu = $w['batch'][$cpu]['bytes'] ?? 0;
            check($chat > 0 && $chat >= 3 * $chatCpu, "round $round: the chat is not on the card: " . json_encode($w));
            check($batchCpu > 0 && $batch * 10 <= $batchCpu, "round $round: the batch is not on the CPU: " . json_encode($w));
            $first ??= $w;
            check($w === $first, "round $round: the weights moved between turns: " . json_encode([$first, $w]));
        }
        $x = $p->explain();
        explain_consistent($p, $x, __LINE__ . '');
        echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
        check(str_contains($x, 'at 2.19 GB/s, the device\'s link'), "the arrangement did not use the pinned profile (link 2.19 GB/s):\n$x");
        check(str_contains($x, 'weights moved off a device 0 times'), "models were moved on and off:\n$x");
        // (explain() names the chat's card, in whichever of the three forms; the batch's numbers and its choice are the same in all of them)
        check(preg_match("/'chat' \\(interactive, [^\\n]*: (all of it \\([^)]*\\)|[0-9.]+ GB of it|up to [0-9.]+ GB) on $gpu[0]/m", $x) === 1, "explain() does not put the chat on the card:\n$x");
        check(preg_match("/'batch' \\(background, [^\\n]*On ggml-cpu:0: about [^\\n]*Swapping: about [^\\n]*Chose ggml-cpu:0/", $x) === 1, "explain() does not give the batch's numbers and its choice of the CPU:\n$x");
        check($p->memory()['refused'] === 0, 'refused');
    } finally {
        putenv('SKEIN_ARRANGE_MEASURED');
        putenv($envProfile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$envProfile");
        array_map('unlink', glob("$cache/*") ?: []);
        @rmdir($cache);
    }
});
/** a project cache directory with a fixed device profile (a quiet host's: the 3090 of the quick profile; the CPU at 60 GB/s, which puts the estimate of a
 *  background model's runs there at 116 ms, where its quiet runs measured 99 ms), for the arrangements that must decide by the estimates alone
 *  (SKEIN_ARRANGE_MEASURED=0): the same CPU run measured 3.5 s in one process and 2.3 s in another, and the swap or the CPU was chosen by that */
function project_fixed_profile(string $gpu, float $cpuGflops = 480.2): string
{
    $cache = sys_get_temp_dir() . '/skein-arrange-' . getmypid();
    @mkdir($cache);
    $dev = fn(string $kind, float $bw, float $f32, float $over, float $link, bool $unified) => ['kind' => $kind, 'unified' => $unified, 'run_overhead_us' => $over,
        'op_latency_us' => $unified ? 9.0 : 1.9, 'bw_gbps' => $bw, 'matmul_gflops' => ['f32' => $f32, 'f16' => $f32, 'i8' => $f32], 'link_gbps' => $link] + ($unified ? [] : ['hop_latency_us' => 20.0]);
    file_put_contents("$cache/profile.json", json_encode(['version' => 1, 'mode' => 'quick', 'devices' => [
        "ggml:$gpu" => $dev('ggml-cuda', 842.2, 25632.9, 35.6, 2.19, false), 'ggml:ggml-cpu:0' => $dev('ggml-cpu', 60.0, $cpuGflops, 40.0, 0.0, true),
        'reference:cpu' => $dev('reference', 15.0, 3.0, 3.0, 0.0, true)]], JSON_PRETTY_PRINT));
    return $cache;
}
/** what a model's graphs hold on a card, weights and state, as the project reports it (every graph of the model: its name is its identity in the project, and a
 *  Generator's zero-state and padded piece graphs carry it too, listed in no fixed order) */
function project_card_held(Project $q, string $card, string $name): int
{
    $n = 0;
    foreach ($q->memory()['graphs'] as $h) if ($h['name'] === $name) $n += (int)($h['memory']["ggml:$card"]['weights'] ?? 0) + (int)($h['memory']["ggml:$card"]['state'] ?? 0);
    return $n;
}
/** a card budget that two models do not fit together but each fits alone, from what each holds on the card when it is placed over the card and the CPU (a table
 *  only looked up in stays in host memory, so that is less than what a model holds on the card alone). 90% of the two together: the pair is over it by 10%, however
 *  the arrangement splits a model between the card and the CPU (that moves with the measured run costs), and each is far under it (a size as a string: an int is a TypeError) */
function project_budget_for_pair(array $held): string
{
    check(min($held) > 0 && 1.1 * max($held) <= 0.9 * array_sum($held), 'measured on the card: ' . json_encode($held));
    return sprintf('%dM', intdiv((int)(0.9 * array_sum($held)), 1 << 20));
}
t('project: arranging weighs the costs per round: a model that runs once per round with a long prompt is swapped onto the card rather than run on the CPU, and explain() gives the numbers behind the choice (real models, step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => project_models() . '/qwen3-0.6b', 'encoder' => project_models() . '/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['encoder'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $row = []; for ($i = 0; $i <= 512; $i++) $row[] = ($i * 7 + 3) % 1000;
    $in = ['tokens' => next_token_batch($row)['tokens']];
    $want = project_flat(project_on('ggml', $gpu[0])->compute(load($dirs['encoder'])->forward(512), $in, 'logits')[0]);
    // either's weights and state fit, not both (memory limits are guidance: a run's temporary memory is not counted): the budget from what each holds on the
    // card when placed over the card and the CPU, measured here (a constant 2500M went stale when a device's plans stopped counting their shared activations
    // twice, cleanup 7; a budget from what each holds alone on the card went stale when the chat's table stayed in host memory: both then fitted)
    $placedAlone = ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']];
    $alone = [];
    foreach (['chat', 'encoder'] as $n) {
        $q = new Project([$gpu[0], 'ggml:ggml-cpu:0'], prefer: 'accuracy');
        if ($n === 'chat') { $gq = new Skein\models\Generator($q->load($dirs['chat'], 'chat', 'interactive'), 512, ['backend' => 'auto'] + $placedAlone); project_tokens($gq, [9707, 11, 1879], 1); }
        else { $eq = load($dirs['encoder'])->forward(512); $q->add($eq, name: 'encoder', backend: 'auto', options: $placedAlone); $q->compute($eq, $in, 'logits'); }
        $alone[$n] = project_card_held($q, $gpu[0], $n);
        unset($gq, $eq, $q);
    }
    // (not project_budget_for_pair(): the encoder alone holds all 2.1 GB of it on the card, next to the chat only 1.4 GB, so 90% of the alone figures' sum was
    // over the real pair and both fitted.) 15% over the larger one alone: each fits alone with margin, and the pair, at least the larger and a good part of the
    // other, is over it by far, however the arrangement splits the models; the swap is forced by memory alone
    check(1.15 * max($alone) <= 0.9 * array_sum($alone) && min($alone) > 0, 'measured on the card: ' . json_encode($alone));
    $budget = sprintf('%dM', intdiv((int)(1.15 * max($alone)), 1 << 20));
    // the CPU at 150 GFLOPS: its run of 512 tokens then costs about 3.5 s, what it measured on a quiet machine (the 3090's link 2.19 GB/s: the swap about 2 s)
    $cache = project_fixed_profile($gpu[0], 150.0);
    $envProfile = getenv('SKEIN_PROFILE');
    putenv('SKEIN_PROFILE');
    putenv('SKEIN_ARRANGE_MEASURED=0');
    try {
    $p = new Project([$gpu[0] => ['budget' => $budget], 'ggml:ggml-cpu:0'], prefer: 'accuracy', cache: $cache);
    $p->setRunsPerRound('chat', 30);      // a conversation's tokens
    $p->setRunsPerRound('encoder', 1);    // once per round, 512 tokens at a time
    $placed = ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']];
    $chat = new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, ['backend' => 'auto'] + $placed);
    $enc = load($dirs['encoder'])->forward(512);
    $p->add($enc, name: 'encoder', backend: 'auto', options: $placed);
    $chatAlone = null;
    for ($round = 0; $round < 3; $round++) {
        $t = project_tokens($chat, [9707, 11, 1879], 30);
        $chatAlone ??= $t;
        check($t === $chatAlone, "round $round: the chat gave other tokens");
        $got = project_flat($p->compute($enc, $in, 'logits')[0]);
        close($got, $want, 5e-2, "round $round: the encoder's logits");
    }
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
    echo preg_replace('/^/m', '     | ', rtrim($x)), "\n";
    check(preg_match("/'encoder' \\(normal, 1 run per round \\(given\\)\\): [^\\n]*On ggml-cpu:0: about [^\\n]* more per round[^\\n]*Swapping: about [^\\n]*Chose swapping/", $x) === 1, "the encoder was not swapped, with the numbers:\n$x");
    check(str_contains($x, "moved 'chat'") && str_contains($x, "brought 'chat' back"), "the models were not swapped:\n$x");
    // (cleanup 4) a swapped model that has run and is arranged again, with no hint of its own (the encoder runs once per round, as counted): the arrangement
    // keeps its place and its why says "Chose swapping", and the note of what came of it ("So far ...") went missing with the kept swap, while the device
    // section listed its runs
    $q = new Project([$gpu[0] => ['budget' => $budget], 'ggml:ggml-cpu:0'], prefer: 'accuracy', cache: $cache);
    $q->setRunsPerRound('chat', 30);
    $chat2 = new Skein\models\Generator($q->load($dirs['chat'], 'chat', 'interactive'), 512, ['backend' => 'auto'] + $placed);
    $enc2 = load($dirs['encoder'])->forward(512);
    $q->add($enc2, name: 'encoder', backend: 'auto', options: $placed);
    for ($round = 0; $round < 2; $round++) {
        project_tokens($chat2, [9707, 11, 1879], 30);
        $q->compute($enc2, $in, 'logits');
    }
    $q->setRunsPerRound('chat', 31);   // arranged again
    $x2 = $q->explain();
    explain_consistent($q, $x2, __LINE__ . '');
    check(preg_match("/^  'encoder' \\(normal, [^\\n]*Chose swapping[^\\n]*So far /m", $x2) === 1, "the encoder's arranged line does not say what came of its swapping:\n$x2");
    } finally {
        putenv('SKEIN_ARRANGE_MEASURED');
        putenv($envProfile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$envProfile");
        array_map('unlink', glob("$cache/*") ?: []);
        @rmdir($cache);
    }
});
t('project: models made for one device are arranged when the user allows it (load(..., devices: \'any\'), or new Project(movable: true)); without it they keep their device and explain() gives the hint (real models, step 8)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['chat' => project_models() . '/qwen3-0.6b', 'batch' => project_models() . '/qwen2.5-0.5b'];
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dirs['chat']) || !is_dir($dirs['batch'])) { echo "     (skipped: it needs ggml-cuda, ggml-cpu, ~/models/qwen3-0.6b and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $prompt = [9707, 11, 1879];
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $alone = [];
    $aloneGen = [];
    foreach ($dirs as $n => $d) $alone[$n] = project_tokens($aloneGen[$n] = new Skein\models\Generator(load($d, project: project_speed()), 512, $opts), $prompt, 6);
    // the budget from what each model holds on the card when placed over the card and the CPU with no budget, measured here: the pair is over it by 10%
    // however the arrangement splits a model between the card and the CPU (a constant 3200M left the swap to about 0.5 GB of that split, which moves with
    // the measured run costs)
    $q = new Project([$gpu[0], 'ggml:ggml-cpu:0'], movable: true, prefer: 'speed');
    $gq = ['chat' => new Skein\models\Generator($q->load($dirs['chat'], 'chat', 'interactive'), 512, $opts), 'batch' => new Skein\models\Generator($q->load($dirs['batch'], 'batch', 'background'), 512, $opts)];
    foreach ($gq as $x) project_tokens($x, $prompt, 1);
    $budget = project_budget_for_pair(['chat' => project_card_held($q, $gpu[0], 'chat'), 'batch' => project_card_held($q, $gpu[0], 'batch')]);
    unset($gq, $q);
    // (this test is about who is arranged, not about what the arrangement measures: swapping or the CPU was chosen by costs that differ by 10% (1.4 s a round
    // swapping at the default link of 7 GB/s, 1.5 to 1.7 s on the CPU at the speed measured that time), and where the model sat then moved between runs.
    // The estimates alone, from the fixed profile the sibling test uses: the swap at its link of 2.19 GB/s costs 4 s a round, the CPU 1.7 s)
    $cache = project_fixed_profile($gpu[0]);
    $envProfile = getenv('SKEIN_PROFILE');
    putenv('SKEIN_PROFILE');
    putenv('SKEIN_ARRANGE_MEASURED=0');
    try {
    foreach (['per model', 'project-wide'] as $how) {
        $p = $how === 'project-wide' ? new Project([$gpu[0] => ['budget' => $budget], 'ggml:ggml-cpu:0'], movable: true, prefer: 'speed', cache: $cache) : new Project([$gpu[0] => ['budget' => $budget], 'ggml:ggml-cpu:0'], prefer: 'speed', cache: $cache);
        $any = $how === 'project-wide' ? null : 'any';
        $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive', devices: $any), 512, $opts),
              'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background', devices: $any), 512, $opts)];
        $where = [];   /* (compiler 4) per round, where explain() says each model is: given with a mismatch */
        for ($round = 0; $round < 3; $round++) foreach ($g as $n => $x) {
            $got = project_tokens($x, $prompt, 6);
            preg_match("/'$n' \\([^\\n]*/", $p->explain(), $m);
            $where[$n][] = "round $round: " . ($m[0] ?? '?');
            if ($got !== $alone[$n]) check(false, "$how, round $round: $n gave other tokens: " . project_token_diff($x, $aloneGen[$n], $prompt, $got, $alone[$n]) . "\n" . implode("\n", $where[$n]));
        }
        $x = $p->explain();
        explain_consistent($p, $x, __LINE__ . '');
        check(str_contains($x, 'weights moved off a device 0 times') && preg_match("/'batch' \\(background, [^\\n]*ggml-cpu:0/", $x) === 1, "$how: not arranged:\n$x");
        unset($g, $p);
    }
    } finally {
        putenv('SKEIN_ARRANGE_MEASURED');
        putenv($envProfile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$envProfile");
        array_map('unlink', glob("$cache/*") ?: []);
        @rmdir($cache);
    }
    // pinned (the default): they take turns on the card, and explain() says how to avoid it
    $p = new Project([$gpu[0] => ['budget' => $budget]], prefer: 'speed');
    $g = ['chat' => new Skein\models\Generator($p->load($dirs['chat'], 'chat', 'interactive'), 512, $opts), 'batch' => new Skein\models\Generator($p->load($dirs['batch'], 'batch', 'background'), 512, $opts)];
    for ($round = 0; $round < 3; $round++) foreach ($g as $x) project_tokens($x, $prompt, 6);
    check(str_contains($p->explain(), 'Each of them runs on one device; placed over several'), "no hint:\n" . $p->explain());
});

t('project: models loaded and released in a loop inside a project leave the device memory flat (step 9: the plans of a project\'s graphs go with them)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = project_models() . '/qwen2.5-0.5b';
    $smi = trim((string)@shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null'));
    if (!$gpu || !is_dir($dir) || !is_numeric($smi)) { echo "     (skipped: it needs ggml-cuda, nvidia-smi and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $used = fn() => (int)trim((string)shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0'));
    $p = new Project([$gpu[0] => ['budget' => '8G']], prefer: 'accuracy');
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
            $pa = new Project(["ggml:$devs[0]" => ['budget' => '1G'], 'ggml:ggml-cpu:0'], cache: $dirs[0], prefer: 'accuracy');
            $pb = new Project(["ggml:$devs[0]" => ['budget' => '1'], 'ggml:ggml-cpu:0'], cache: $dirs[1], prefer: 'accuracy');   // (nothing fits there: all of it on the CPU)
            foreach ([$pa, $pb] as $px) $px->add($base, name: 'tiny', backend: 'auto', options: ['devices' => ["ggml:$devs[0]", 'ggml:ggml-cpu:0']]);
            $ra = project_flat($pa->compute($base, $in, 'logits')[0]);
            $rb = project_flat($pb->compute($base, $in, 'logits')[0]);
            close($ra, $rb, 1e-3, 'the two projects compute the same');
            // each project placed it within its own budget: A offers it the card (1 GB: all of it, or its placement finds the CPU better for
            // so small a model), B nothing (their plans are kept apart by their budgets)
            $aLine = "/'tiny' \\(normal, [^\\n]*: (all of it \\([^)]*\\) on $devs[0]|none on $devs[0]: its placement does not use it even with the whole budget \\(1.00 GB\\))/";
            check(preg_match($aLine, $pa->explain()) === 1, 'project A: ' . $pa->explain());
            check(preg_match("/'tiny' \\(normal, [^\\n]*: none on $devs[0]/", $pb->explain()) === 1 && preg_match($aLine, $pb->explain()) === 0, 'project B: ' . $pb->explain());
            $pa->compute($base, $in, 'logits');
            check(preg_match($aLine, $pa->explain()) === 1, 'project A changed after B: ' . $pa->explain());
            check(str_contains((string)@file_get_contents("$dirs[0]/placement-learned.json"), "speed|ggml:$devs[0]|"), 'project A\'s measurements of the card are not in its cache: ' . json_encode(glob("$dirs[0]/*")));
        } finally {
            putenv($profile === false ? 'SKEIN_PROFILE' : "SKEIN_PROFILE=$profile");
        }
        $p = new Project(cache: $dirs[0], prefer: 'accuracy');
        check($p->cacheDir() === $dirs[0] && is_dir($dirs[0]), 'cacheDir()');
        $m = $p->load(__DIR__ . '/data/llama-tiny', 'tiny');
        check($m->tuneFile() === "$dirs[0]/tune.json", 'tuneFile(): ' . var_export($m->tuneFile(), true));
        check(load(__DIR__ . '/data/llama-tiny')->tuneFile() === Skein\models\Tune::defaultFile(), 'outside a project: the default file');
    } finally {
        foreach ($dirs as $d) { array_map('unlink', glob("$d/*") ?: []); @rmdir($d); }
    }
});
t('project: a project folder (step 10): save() writes project.json (devices and budgets, lease timeout, hold window, models by path with their ranks, runs per round, movable) and its measurements; open() gives the same project with the folder as its cache, models loaded by name; opened on other drivers or devices, the measurements go to stale/ and devices are mapped by kind, said in explain()', function () {
    $tmp = sys_get_temp_dir() . '/skein-folder-' . getmypid();
    $rm = function ($d) use (&$rm) { foreach (glob("$d/{,.}[!.]*", GLOB_BRACE) ?: [] as $f) is_dir($f) && !is_link($f) ? $rm($f) : unlink($f); @rmdir($d); };
    try {
        $gpus = array_values(array_map(fn($d) => $d['backend'] . ':' . $d['name'], array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !str_contains($d['name'], 'cpu') && !str_starts_with($d['name'], 'ggml-rpc'))));
        $devs = ['cpu' => ['fraction' => 0.5]] + ($gpus ? [$gpus[0] => ['budget' => '3G', 'reserve' => '256M']] : []);
        $p = new Project($devs, leaseTimeout: 5.0, holdWindow: 0.25);   // (default settings: what open() gives back)
        $m = $p->load(__DIR__ . '/data/llama-tiny', 'tiny', 'interactive');
        $p->load(__DIR__ . '/data/qwen3_5-tiny', 'q', 'background', devices: 'any');
        $p->setRunsPerRound('tiny', 12);
        $want = $p->compute($m->forward(4), ['tokens' => next_token_batch([3, 1, 4, 1, 5])['tokens']], 'logits')[0];
        check(array_keys($p->models()) === ['q', 'tiny'] && $p->models()['tiny']['rank'] === 'interactive' && $p->models()['tiny']['runs_per_round'] == 12 && $p->models()['q']['devices'] === 'any', json_encode($p->models()));
        $p->save("$tmp/a");
        $j = json_decode(file_get_contents("$tmp/a/project.json"), true);
        check($j['lease_timeout'] == 5 && $j['hold_window'] == 0.25 && $j['runs_per_round'] === ['tiny' => 12] && $j['movable_models'] === ['q'] && $j['models']['tiny']['path'] === realpath(__DIR__ . '/data/llama-tiny'), json_encode($j));
        $cpu = array_values(array_filter($j['devices'], fn($d) => $d['target'] === 'cpu'));
        check(count($cpu) === 1 && $cpu[0]['fraction'] == 0.5 && $cpu[0]['kind'] === 'cpu', json_encode($j['devices']));
        if ($gpus) { $g = array_values(array_filter($j['devices'], fn($d) => $d['target'] === $gpus[0])); check(count($g) === 1 && $g[0]['budget'] === 3 << 30 && $g[0]['reserve'] === 256 << 20, json_encode($j['devices'])); }
        check($p->folder() === "$tmp/a" && $p->cacheDir() === "$tmp/a", 'folder and cache after save(): ' . $p->folder() . ', ' . $p->cacheDir());
        // opened again (this machine): the same settings, no notes; a model by its name, with its rank
        $o = Project::open("$tmp/a");
        check($o->holdWindow() === 0.25 && $o->cacheDir() === "$tmp/a" && $o->folder() === "$tmp/a" && $o->models() == $p->models(), 'opened: ' . json_encode($o->models()));
        check(!str_contains($o->explain(), 'Opened from'), 'notes on the machine it was saved on: ' . $o->explain());
        $om = $o->load('tiny');
        check($om->setting('rank') === 'interactive' && $om->setting('name') === 'tiny' && $om->tuneFile() === "$tmp/a/tune.json", json_encode([$om->setting('rank'), $om->setting('name')]));
        check(project_flat($o->compute($om->forward(4), ['tokens' => next_token_batch([3, 1, 4, 1, 5])['tokens']], 'logits')[0]) === project_flat($want), 'the opened model computes otherwise');
        check($o->load('q')->setting('devices') === 'any', 'devices any not kept');
        // another machine: other drivers, a device of a kind that is here under another name, a budget larger than the device
        file_put_contents("$tmp/a/tune.json", '{}'); file_put_contents("$tmp/a/placement-learned.json", '{}');
        $j['fingerprint'] = 'drivers|another-kernel;' . $j['fingerprint'];
        if ($gpus) foreach ($j['devices'] as &$d) if ($d['target'] === $gpus[0]) { $d['target'] = 'ggml:ggml-elsewhere:0'; $d['budget'] = 1 << 50; }
        unset($d);
        file_put_contents("$tmp/a/project.json", json_encode($j));
        $o2 = Project::open("$tmp/a");
        $x = $o2->explain();
        explain_consistent($o2, $x, __LINE__ . '');
        echo "     | " . str_replace("\n", "\n     | ", trim(substr($x, strpos($x, 'Opened from'), strpos($x . "\n\n", "\n\n", strpos($x, 'Opened from')) - strpos($x, 'Opened from')))) . "\n";
        check(str_contains($x, "Opened from $tmp/a") && str_contains($x, 'saved on other devices or drivers than these') && is_file("$tmp/a/stale/tune.json") && is_file("$tmp/a/stale/placement-learned.json") && !is_file("$tmp/a/tune.json"), "stale measurements:\n$x");
        if ($gpus) check(preg_match("~ggml:ggml-elsewhere:0 \\(a GPU[^)]*\\) is not here: ggml:[^ ]+ \\(a GPU~", $x) === 1 && str_contains($x, 'is more than the device has'), "devices not mapped by kind:\n$x");
        // copies of the models when asked: referred to inside the folder
        $p->save("$tmp/b", copyModels: true);
        $jb = json_decode(file_get_contents("$tmp/b/project.json"), true);
        check($jb['models']['tiny']['path'] === 'models/llama-tiny' && is_file("$tmp/b/models/llama-tiny/config.json"), json_encode($jb['models']));
        check(Project::open("$tmp/b")->models()['tiny']['path'] === "$tmp/b/models/llama-tiny", 'a copied model is not found inside the folder');
        try { Project::open("$tmp/none"); check(false, 'a missing folder opened'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'no project.json'), $e->getMessage()); }
    } finally {
        $rm($tmp);
    }
});
/**
 * Step 11's groundwork: a text-to-image pipeline wired from the families' models (FamiliesTest: synthetic weights, not Stable Diffusion): the
 * text encoder (the BERT family's embeddings, blocks and final norm, averaged over the tokens), the UNet family's noise predictor conditioned on
 * it (its time embedding plus 8 of the text's 16 features) with a DDIM update in its graph, run once per step, and the VAE family's decoder on
 * every 4 values of the latent. The latent is $S x $S (the families' weights are small; the work, and so where it runs best, grows with it).
 * Each is a graph of its own: name => Graph.
 */
function pipeline_graphs(int $S = 256): array
{
    $ref = fam_ref();
    $P = fn(string $fam) => array_map('fam_tensor', $ref[$fam]['params']);
    $alpha = Buffers\Buffer::fromString(pack('g*', ...$ref['alpha_bar']))->view(DType::Float32, [10]);
    // text: tokens [2, 8] -> cond [2, 16]
    $b = $P('bert');
    $tokens = new Input('tokens', DType::Int64, [2, 8]);
    $h = new LayerNorm(new Take($b['tok_emb'], $tokens, 0) + $b['pos_emb'], $b['emb_ln.weight'], $b['emb_ln.bias']);
    for ($i = 0; $i < 2; $i++) $h = new TransformerBlock($h, block_params($b, "blocks.$i."), heads: 2, causal: false);
    $text = new Graph(['cond' => new Mean(new LayerNorm($h, $b['ln.weight'], $b['ln.bias']), 1)]);
    // a UNet step: x [2, 1, S, S] at step t (Int64 [2]) with cond -> x at the step before (DDIM, eta 0)
    $u = $P('unet');
    $x = new Input('x', DType::Float32, [2, 1, $S, $S]); $t = new Input('t', DType::Int64, [2]); $cond = new Input('cond', DType::Float32, [2, 16]);
    $freqs = Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => \exp(-\log(100.0) * $i / 4), range(0, 3))))->view(DType::Float32, [1, 4]);
    $ang = new Reshape(new Cast($t, DType::Float32), [2, 1]) * $freqs;
    $temb = new Silu(new Affine(new Concat([new Sin($ang), new Cos($ang)], 1), $u['time.weight'], $u['time.bias'])) + new Slice($cond, [[null, null], [0, 8]]);
    $h1 = new Silu(new GroupNorm(new Conv2d($x, $u['conv1.weight'], $u['conv1.bias'], padding: 1), 2, $u['gn1.weight'], $u['gn1.bias'])) + new Reshape($temb, [2, 8, 1, 1]);
    $mid = new Silu(new Conv2d(new AvgPool2d($h1, 2), $u['conv2.weight'], $u['conv2.bias'], padding: 1));
    $eps = new Conv2d(new Concat([new UpsampleNearest2d($mid, 2), $h1], 1), $u['conv3.weight'], $u['conv3.bias'], padding: 1);
    $ab = new Reshape(new Take($alpha, $t, 0), [2, 1, 1, 1]);
    $abPrev = new Reshape(new Take($alpha, new Maximum($t - 1, 0), 0), [2, 1, 1, 1]);
    $x0 = ($x - new Sqrt(1.0 - $ab) * $eps) / new Sqrt($ab);
    $unet = new Graph(['x' => new Sqrt($abPrev) * $x0 + new Sqrt(1.0 - $abPrev) * $eps]);
    // decode: every 4 values of the latent -> 12 values
    $v = $P('vae');
    $lat = new Input('x', DType::Float32, [2, 1, $S, $S]);
    $z = new Reshape($lat, [intdiv(2 * $S * $S, 4), 4]);
    $vae = new Graph(['image' => new Affine(new Tanh(new Affine($z, $v['dec.weight'], $v['dec.bias'])), $v['out.weight'], $v['out.bias'])]);
    return ['text' => $text, 'unet' => $unet, 'vae' => $vae];
}

/** the pipeline run once: [the latent after each step, the image] */
function pipeline_run(Project $p, array $g, int $steps, int $S = 256, ?array &$ins = null): array
{
    $tokens = Buffers\Buffer::fromString(pack('q*', 1, 5, 2, 7, 3, 0, 4, 9, 6, 2, 8, 1, 11, 3, 0, 5))->view(DType::Int64, [2, 8]);
    $cond = $p->compute($g['text'], $ins['text'] = ['tokens' => $tokens])[0];
    $x = Buffers\Buffer::fromString(pack('g*', ...array_map(fn($i) => \sin($i * 0.37), range(1, 2 * $S * $S))))->view(DType::Float32, [2, 1, $S, $S]);   // (the starting noise, fixed)
    $xs = [];
    for ($s = $steps; $s >= 1; $s--) {
        $x = $p->compute($g['unet'], $ins['unet'] = ['x' => $x, 't' => Buffers\Buffer::fromString(pack('q*', $s, $s))->view(DType::Int64, [2]), 'cond' => $cond])[0];
        $xs[] = project_flat($x);
    }
    return [$xs, project_flat($p->compute($g['vae'], $ins['vae'] = ['x' => $x])[0])];
}

t('project: a text-to-image pipeline (step 11 groundwork; the families\' text encoder, UNet and VAE decoder, synthetic weights): text once, the UNet 6 times, decode once, in one project over a GPU and the CPU, gives what each model gives alone; with a card budget too small for all three it still does, and explain() says where each went (the UNet on the card) and that nothing was refused', function () {
    $all = array_values(array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !str_contains($d['name'], 'cpu') && !str_starts_with($d['name'], 'ggml-rpc')));
    if (!$all || !in_array('ggml-cpu:0', project_ggml_devices(), true)) { echo "     (skipped: it needs a ggml GPU and ggml-cpu)\n"; return; }
    $gpu = $all[0]['name']; $unified = $all[0]['host_accessible'];
    $devices = ["ggml:$gpu", 'ggml:ggml-cpu:0'];
    $steps = 6;
    [$wantXs, $wantImage] = pipeline_run(new Project(prefer: 'accuracy', backend: 'auto', options: ['devices' => $devices]), pipeline_graphs(), $steps);   // each model alone (a project of its own, no budget)
    $close = function (array $got, array $want, string $what) {
        $m = max(array_map('abs', $want)) ?: 1.0;
        $d = max(array_map(fn($a, $b) => abs($a - $b), $got, $want));
        check($d <= 1e-4 * $m, "$what: differs by $d (largest $m)");
    };
    $inProject = function (Project $p) use ($devices, $steps) {
        $p->setRunsPerRound('unet', $steps); $p->setRunsPerRound('text', 1); $p->setRunsPerRound('vae', 1);
        $gs = [];
        foreach (pipeline_graphs() as $n => $g) { $p->add($g, name: $n, rank: $n === 'unet' ? 'normal' : 'background', backend: 'auto', options: ['devices' => $devices]); $gs[$n] = $g; }
        pipeline_run($p, $gs, $steps);   // (arranged by the hints, compiled)
        $r = pipeline_run($p, $gs, $steps, ins: $ins);
        return [$gs, $r, $ins];
    };
    // 1. one project, no budget: the same results; every model on the card
    $p = new Project(prefer: 'accuracy');
    [$gs, [$xs, $image], $ins] = $inProject($p);
    foreach ($xs as $i => $x) $close($x, $wantXs[$i], 'the latent after step ' . ($i + 1));
    $close($image, $wantImage, 'the image');
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
    if ($unified) {   // (one memory for the GPU and the CPU: nothing to arrange; the placement chooses where each runs)
        echo "     | " . str_replace("\n", "\n     | ", trim($x)) . "\n";
        check(str_contains($x, '0 refused') && substr_count($x, "in host memory, which ") === 3, "unified memory:\n$x");
    } else check(str_contains($x, '0 refused') && preg_match("/'unet' \\(normal, 6 runs per round \\(given\\)\\): all of it \\([^)]*\\) on (ggml-)?$gpu\\n/", $x) === 1 && project_held($p, 'unet', "ggml:$gpu") > 0, "no budget (the UNet on the card):\n$x");
    // 2. a card budget that holds the UNet and only part of the rest, by the placement's own estimates on the card (what it fits a budget
    // with; what a model was measured to hold can be less). Not on unified memory: there the card's budget is the CPU's too
    if ($unified) { echo "     (a card budget: skipped on unified memory)\n"; return; }
    $held = [];
    foreach (['text', 'unet', 'vae'] as $n) { $held[$n] = 0; foreach ($p->placement($gs[$n], $ins[$n])['stages'] as $st) if ($st['target'] === "ggml:$gpu") $held[$n] += $st['weights'] + $st['state'] + $st['activations'] + $st['workspace']; }
    check($held['unet'] > 0, 'the UNet has no stage on the card without a budget: ' . json_encode($held));
    // (the backend's own memory on the card, its workspace, is paid once, by the UNet: round 53; and ggml's working memory is one buffer the
    // plans of a device share, the UNet's the largest: round 54. The others need their weights and state)
    foreach (['text', 'vae'] as $n) foreach ($p->placement($gs[$n], $ins[$n])['stages'] as $st) if ($st['target'] === "ggml:$gpu") $held[$n] -= $st['workspace'] + $st['activations'];
    // The budget: what the arrangement itself said the UNet needs on the card in the project above ("all of it (N MB)"), rounded up to the next MB. The UNet then
    // fits and 1 MB or less is left: the text encoder (19 KB) fits beside it, the VAE decoder (2 MB) does not. The placement()'s stage figures summed above are
    // not the arrangement's (they were 7 MB under it in one run, 50 MB over it in another), so a budget from them left either the UNet split or all three on the card
    check(preg_match("/'unet' \\(normal, 6 runs per round \\(given\\)\\): all of it \\((\\d+) MB\\)/", $x, $um) === 1, "the UNet's need on the card is not in explain():\n$x");
    $budget = ((int)$um[1] + 1) . 'M';
    unset($gs, $p);
    $p = new Project([$gpu => ['budget' => $budget], 'ggml:ggml-cpu:0'], prefer: 'accuracy');
    [$gs, [$xs, $image], $ins] = $inProject($p);
    foreach ($xs as $i => $x) $close($x, $wantXs[$i], 'budget: the latent after step ' . ($i + 1));
    $close($image, $wantImage, 'budget: the image');
    $x = $p->explain();
    explain_consistent($p, $x, __LINE__ . '');
    echo "     | " . str_replace("\n", "\n     | ", trim($x)) . "\n";
    // The arrangement around the budget is the placement's to decide from measured costs (the UNet's 90 MB of working memory may run partly on the CPU, which
    // costs next to nothing for these synthetic models): the UNet is on the card at least in part, something is not wholly on it, and nothing was refused
    $whole = preg_match_all("/^  '(unet|text|vae)' \\([^)]*\\([^)]*\\)\\): all of it \\([^)]*\\) on (ggml-)?$gpu\\n/m", $x);
    check(str_contains($x, '0 refused') && project_held($p, 'unet', "ggml:$gpu") > 0, "budget $budget (the UNet on the card):\n$x");
    check($whole < 3, "nothing was arranged around the budget $budget (all three wholly on the card):\n$x");
    // the text encoder (the smaller) fits next to the UNet: the card's workspace is not paid again by every model (round 53)
    // (only where the placement puts the text encoder on the card at all: with the default speeds, no device profile (SKEIN_PROFILE=none, or
    // none measured), it runs the 19 KB encoder on the CPU without any budget, and there is nothing to fit)
    if ($held['text'] === 0) echo "     (the text encoder is not placed on the card without a budget (no device profile?): its fit next to the UNet is not checked)\n";
    else check(preg_match("/'text' \\(background, 1 run per round \\(given\\)\\): all of it /", $x) === 1, "the text encoder does not fit next to the UNet " . json_encode($held) . ":\n$x");
});

t('project: graphs that are gone leave no weights on the GPU that a new one cannot get: a compile out of device memory frees the cached plans no graph uses (round 49: the plan cache kept every gone graph\'s weights, and the card ran out after a dozen models)', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = project_models() . '/qwen2.5-0.5b';
    if (!$gpu || !is_dir($dir)) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $in = ['tokens' => next_token_batch([1, 2, 3, 4, 5])['tokens']];
    $want = null;
    $pb = project_on('ggml', $gpu[0]);
    for ($i = 0; $i < 16; $i++) {   // more models than a 24 GB card holds at once (1.84 GB of weights each)
        $g = load($dir)->forward(4);   // (a model loaded again: other tensors, its own plan)
        $got = project_flat($pb->compute($g, $in, 'logits')[0]);
        $want ??= $got;
        check($got === $want, "model $i: other logits");
        unset($g, $got);
    }
});
t('project: a placed graph is placed within the project\'s budgets (not checked after placement): its stages on the GPU fit the budget, and it computes what it computes unplaced', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dir = project_models() . '/qwen2.5-0.5b';
    if (!$gpu || !in_array('ggml-cpu:0', project_ggml_devices(), true) || !is_dir($dir)) { echo "     (skipped: it needs ggml-cuda, ggml-cpu and ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');
    $row = []; for ($i = 0; $i <= 64; $i++) $row[] = ($i * 7 + 3) % 100;
    $in = ['tokens' => next_token_batch($row)['tokens']];
    $base = load($dir)->forward(64);
    $want = project_flat(project_on('ggml', $gpu[0])->compute($base, $in, 'logits')[0]);
    foreach (['2G', '1500M'] as $budget) {
        $p = new Project([$gpu[0] => ['budget' => $budget], 'ggml:ggml-cpu:0'], prefer: 'accuracy');
        $p->add($base, name: 'placed', backend: 'auto', options: ['devices' => ["ggml:$gpu[0]", 'ggml:ggml-cpu:0']]);
        $got = project_flat($p->compute($base, $in, 'logits')[0]);
        $pl = $p->placement($base, $in);
        // (compiler round 8) what the backend keeps for itself on the card, its workspace, is there once however many stages run there (round
        // 53: the plan counts it once a device). Added per stage, a plan of two stages on the card was counted 615 MB over what it holds:
        // the figures a plan is fitted with are its stages' own now (decision 45), a third of the old guess for this model, and the
        // planner runs a second, small stage on the card
        $on = 0; $cpu = 0; $ws = 0;
        foreach ($pl['stages'] as $s) {
            if ($s['target'] === "ggml:$gpu[0]") { $on += $s['weights'] + $s['state'] + $s['activations']; $ws = max($ws, $s['workspace']); }
            if ($s['target'] === 'ggml:ggml-cpu:0') $cpu += $s['weights'];
        }
        $on += $ws;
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
            $alone = project_tokens(new Skein\models\Generator(load(__DIR__ . '/data/qwen3_5-tiny', project: P()), 32, $opts), [5, 17, 3], 6);
            // (on unified memory the device's memory is host memory: a budget for 'cpu' would be the device's too; with a spill directory
            // what is not dropped goes there, keeping it in host memory frees nothing)
            $p = str_contains($dev, 'metal') ? new Project(spill: $dir, prefer: 'accuracy') : new Project(['cpu' => ['budget' => '1', 'role' => 'overflow']], spill: $dir, prefer: 'accuracy');
            $a = project_tiny($p, 'qwen3_5-tiny', 'background', $opts);
            $b = project_tiny($p, 'llama-tiny', 'normal', $opts);
            project_tokens($a, [5, 17, 3], 6); project_tokens($b, [5, 17, 3], 6);
            $ha = project_held($p, 'qwen3_5-tiny', "ggml:$dev", true); $hb = project_held($p, 'llama-tiny', "ggml:$dev", true);
            $p->setBudget($dev, (string)($ha + $hb - (min($ha, $hb) >> 2)));   // (one at a time, not both: see the test of eviction on every ggml device)
            project_tokens($b, [5, 17, 3], 6);   // qwen3_5-tiny goes: its transformed weights cannot stay in 1 byte of host memory
            check(str_contains($p->explain(), 'written to the spill directory'), "$dev: nothing spilled:\n" . $p->explain());
            check(project_tokens($a, [5, 17, 3], 6) === $alone, "$dev: other tokens after the spill directory");
            check(glob("$dir/skein-spill-*") === [], "$dev: spill files left: " . json_encode(glob("$dir/*")));
        }
    } finally {
        array_map('unlink', glob("$dir/*")); @rmdir($dir);
    }
});

t('round 100: a model dropped without gc_collect_cycles() gives its device memory back at once (ggml-cuda; nvidia-smi): Qwen2.5 0.5B (the Llama class) and Qwen3.5 0.8B, generating alone and in a project; before, a cycle (the Generator\'s step-graph closure holding $this; AddRmsNorm\'s ->norm) kept it until PHP\'s collector happened to run, and in the default project the cached plan kept the weights until a compile ran out of memory', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = ['qwen2.5' => project_models() . '/qwen2.5-0.5b', 'qwen3.5' => getenv('QWEN35_DIR') ?: project_models() . '/qwen35-0.8b-bf16'];
    $smi = trim((string)@shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null'));
    if (!$gpu || !is_numeric($smi) || !is_dir($dirs['qwen2.5']) || !is_dir($dirs['qwen3.5'])) { echo "     (skipped: it needs ggml-cuda, nvidia-smi, ~/models/qwen2.5-0.5b and Qwen3.5 0.8B)\n"; return; }
    ini_set('memory_limit', '-1');
    $used = fn() => (int)trim((string)shell_exec('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0'));
    $was = gc_enabled();
    gc_disable();
    try {
        gc_collect_cycles();
        foreach ($dirs as $name => $dir) foreach ([false, true] as $inProject) {
            $before = $used();
            $p = $inProject ? new Project(prefer: 'accuracy') : null;
            $m = $p ? $p->load($dir, 'm', 'normal') : load($dir);
            $g = new Skein\models\Generator($m, 512, ['backend' => 'ggml', 'device' => $gpu[0]]);
            project_tokens($g, [1, 2, 3], 3);
            $held = $used();
            unset($g, $m, $p);
            $after = $used();
            $what = "$name" . ($inProject ? ' in a project' : '');
            check($held - $before > 500, "$what: the model did not use the card ($before MiB before, $held MiB with it)");
            check($after - $before < 200, "$what: the device memory was not given back when the model went ($before MiB before, $held MiB with it, $after MiB after)");
            check(gc_collect_cycles() === 0, "$what: objects in reference cycles");
        }
    } finally {
        if ($was) gc_enable();
    }
});
