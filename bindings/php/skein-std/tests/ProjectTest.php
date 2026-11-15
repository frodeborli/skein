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

t('project: two real models over a budget on one GPU: the second is refused with DoesNotFitException listing the first, not a CUDA out-of-memory error; moving the first one\'s weights off makes room', function () {
    $gpu = array_values(array_filter(project_ggml_devices(), fn($d) => str_starts_with($d, 'ggml-cuda')));
    $dirs = [getenv('HOME') . '/models/qwen3-0.6b', getenv('HOME') . '/models/qwen2.5-0.5b'];
    if (!$gpu || !is_dir($dirs[0]) || !is_dir($dirs[1])) { echo "     (skipped: it needs ggml-cuda and ~/models/qwen3-0.6b, ~/models/qwen2.5-0.5b)\n"; return; }
    ini_set('memory_limit', '-1');   // real checkpoints: their converted embedding tables
    $p = new Project();
    $opts = ['backend' => 'ggml', 'device' => $gpu[0]];
    $a = $p->load($dirs[0], 'qwen3', 'interactive');
    $b = $p->load($dirs[1], 'qwen2.5');
    $ga = new Skein\models\Generator($a, 64, $opts);
    $ta = iterator_to_array($ga->generate([9707, 11, 1879], 4), false);
    $mem = 0;
    foreach ($p->memory()['graphs'] as $h) foreach ($h['memory'] as $t => $x) if ($t === "ggml:$gpu[0]") $mem = max($mem, $x['total']);
    check($mem > 500 << 20, "qwen3 holds only $mem bytes on $gpu[0]");
    foreach ($p->memory()['graphs'] as $h) foreach ($h['memory'] as $t => $x) check($x['weights'] + $x['working'] === $x['plan_memory'] && $x['source'] === 'plan', "{$h['name']} on $t: " . json_encode($x));
    $p->setBudget($gpu[0], (string)($mem + (300 << 20)));   // room for the first and not for both
    $gb = new Skein\models\Generator($b, 64, $opts);
    try {
        iterator_to_array($gb->generate([9707, 11, 1879], 4), false);
        check(false, 'the second model ran over the budget');
    } catch (Skein\DoesNotFitException $e) {
        $msg = $e->getMessage();
        check(str_contains($msg, "'qwen2.5' does not fit on $gpu[0]") && str_contains($msg, "'qwen3' (interactive, idle: weights") && str_contains($msg, 'Project::setBudget()'), $msg);
        $bd = $e->breakdown;
        check($bd['graph'] === 'qwen2.5' && $bd['held'][0]['name'] === 'qwen3' && $bd['held'][0]['weights'] > 0 && $bd['needs']['weights'] > 0 && $bd['budget'] === $mem + (300 << 20), json_encode($bd));
        echo "     (the message: $msg)\n";
    }
    check($p->memory()['refused'] >= 1, 'the refusal is not counted');
    $ga->graph()->reside('host');   // the first model's weights off the card: the second fits
    $gb->reset();
    $tb = iterator_to_array($gb->generate([9707, 11, 1879], 4), false);
    $alone = iterator_to_array((new Skein\models\Generator(load($dirs[1]), 64, $opts))->generate([9707, 11, 1879], 4), false);
    check($tb === $alone, 'qwen2.5 in the project: ' . json_encode($tb) . ', alone: ' . json_encode($alone));
    // now the first does not fit next to the second (its weights would come back)
    try { $ga->reset(); iterator_to_array($ga->generate([9707, 11, 1879], 4), false); check(false, 'the first model came back over the budget'); }
    catch (Skein\DoesNotFitException $e) { check(str_contains($e->getMessage(), "'qwen3' does not fit") && str_contains($e->getMessage(), "'qwen2.5' (normal, idle"), $e->getMessage()); }
    $p->setBudget($gpu[0]);   // no budget: both run, the first one's tokens as before
    $ga->reset();
    check(iterator_to_array($ga->generate([9707, 11, 1879], 4), false) === $ta, 'qwen3 gave other tokens after its weights went to the host and back');
});
