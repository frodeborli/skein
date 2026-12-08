<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\models\{load};

/** (archs round 11) the tiny Qwen3.5 checkpoint in a directory of its own, with the recipe as model.skein when $recipe is true */
function recipe_dir(bool $recipe): string
{
    $d = sys_get_temp_dir() . '/rm' . getmypid() . ($recipe ? 'r' : 'n'); @mkdir($d);
    foreach (['config.json', 'model.safetensors'] as $f) copy(__DIR__ . "/data/qwen3_5-tiny/$f", "$d/$f");
    if ($recipe) copy(dirname(__DIR__, 4) . '/models/llm/qwen3_5.skein', "$d/model.skein");
    return $d;
}

function rm_dir(string $d): void { array_map('unlink', glob("$d/*")); rmdir($d); }

t('archs round 11: a model.skein next to the weights is the model: load() gives a RecipeLM (no PHP class, no generated facade) whose Generator makes the class\'s greedy tokens; so does the recipe: argument, and a missing recipe is an error', function () {
    $greedy = function (Skein\models\CausalLM $m) {
        $g = new Skein\models\Generator($m, 16, ['backend' => 'reference']);
        return iterator_to_array($g->generate([5, 17, 3], 6), false);
    };
    $want = $greedy(load(__DIR__ . '/data/qwen3_5-tiny', project: P(), slots: 1));
    $a = recipe_dir(true); $b = recipe_dir(false);
    try {
        $m = load($a, project: P());
        check($m instanceof Skein\models\RecipeLM && $m->recipeFile() === "$a/model.skein", 'model.skein: ' . get_class($m));
        check($greedy($m) === $want, 'model.skein: ' . json_encode($greedy($m)) . ' against the class ' . json_encode($want));
        $e = $m->recipe()->explain();
        check(($e['named']['rmsNorm'] ?? 0) > 0 && ($e['named']['attentionSlots'] ?? 0) > 0 && ($e['named']['gatedDeltaRule'] ?? 0) > 0 && !in_array('built', $e['notes'], true), 'explain(): ' . json_encode($e));
        $v = Skein\models\verify($m, ['prompt_ids' => [5, 17, 3], 'output_ids' => $want], ['backend' => 'reference']);
        check($v['ok'] && $v['first_difference'] === null, 'verify: ' . json_encode($v));
        $bad = $want; $bad[2] = ($bad[2] + 1) % 64;
        $v = Skein\models\verify($m, ['prompt_ids' => [5, 17, 3], 'output_ids' => $bad], ['backend' => 'reference']);
        check(!$v['ok'] && $v['first_difference'] === 2, 'verify of a wrong expectation: ' . json_encode($v));
        $m = load($b, project: P(), recipe: "$a/model.skein");
        check($m instanceof Skein\models\RecipeLM, 'recipe: argument');
        check($greedy($m) === $want, 'recipe: argument ' . json_encode($greedy($m)));
        check(load($b, project: P()) instanceof Skein\models\Qwen3_5, 'without a recipe the class of the model_type');
        try { load($b, recipe: "$b/none.skein"); check(false, 'no error'); } catch (InvalidArgumentException $e) { check(str_contains($e->getMessage(), 'none.skein'), $e->getMessage()); }
    } finally { rm_dir($a); rm_dir($b); }
});

t('archs round 11: SkeinApp\'s route stays: a CausalRecipe subclass with its own static path() given to withRecipe() of the class model gives the class\'s greedy tokens', function () {
    $greedy = function (Skein\models\CausalLM $m) {
        return iterator_to_array((new Skein\models\Generator($m, 16, ['backend' => 'reference']))->generate([5, 17, 3], 6), false);
    };
    $m = load(__DIR__ . '/data/qwen3_5-tiny', project: P(), slots: 1);
    $r = new class($m->weights, $m->config, $m->weightDtype, $m->cacheDtype) extends Skein\Llm\CausalRecipe {
        public static function path(): string { return dirname(__DIR__, 4) . '/models/llm/qwen3_5.skein'; }
        public function states(int $cap, int $pool, mixed $kvDtype, mixed $stateDtype): array { return $this->call('states', [$cap, $pool, $kvDtype, $stateDtype], null)['outputs']; }
        public function decoder($tokens, $positions, $slots, $state): array { return $this->call('decoder', [], ['tokens' => $tokens, 'positions' => $positions, 'slots' => $slots, 'state' => $state])['outputs']; }
    };
    check($greedy($m->withRecipe($r)) === $greedy($m), 'withRecipe: ' . json_encode($greedy($m->withRecipe($r))) . ' against ' . json_encode($greedy($m)));
});

t('archs round 11: a GGUF file of an architecture Skein has no mapping for loads with a recipe: its tensors under their own names, its metadata as the recipe\'s cfg (<arch>.a.b is cfg.a.b), greedy tokens as computed on the host; without a recipe the error names the way', function () {
    [$V, $H] = [6, 4];
    $emb = $out = [];
    for ($i = 0; $i < $V * $H; $i++) { $emb[] = sin($i * 1.3 + 0.2); $out[] = cos($i * 0.7 + 0.1); }
    $d = sys_get_temp_dir() . '/ro' . getmypid(); @mkdir($d);
    Skein\gguf\save(['token_embd.weight' => F($emb, [$V, $H]), 'output.weight' => F($out, [$V, $H])], "$d/toy.gguf", [
        'general.architecture' => 'toyarch', 'general.name' => 'toy', 'toyarch.embedding_length' => $H, 'toyarch.block_count' => 1, 'toyarch.vocab_size' => $V,
        'toyarch.attention.head_count' => 2, 'toyarch.rope.freq_base' => 2.0,
    ]);
    // one state pool (the Generator wants one), the embedding of the last token times the output matrix, scaled by cfg's rope.freq_base; cfg.attention.head_count must exist
    file_put_contents("$d/toy.skein", <<<'SK'
skein 1;
states(cfg, cap: int, pool: int, kvDtype, stateDtype) {
    let s = {};
    s[`k.0`] = zeros([pool, cap, cfg.attention.head_count, 2], kvDtype);
    s
}
decoder(cfg) => (tokens: i64[b, t], positions: i64[b], slots: i64[b], w, state) => {
    let x = f32(foreach (tokens as row) => take(w["token_embd.weight"], row, axis: 0));
    let last = reshape(x.slice(t - 1, 1, axis: 1), [b, cfg.hidden_size]);
    let logits = (last @ f32(w["output.weight"]).transpose()) * cfg.rope.freq_base + reshape(f32(positions), [b, 1]) * 0.0;   // (the contract's inputs are all read)
    let st = state;
    let kp = st["k.0"];
    kp[slots] = kp[slots];
    st["k.0"] = kp;
    { logits: logits, next: foreach (logits as row) => argmax(row), out: st }
};
SK);
    try {
        file_put_contents("$d/future.skein", "// requires skein 99.0.0\n" . file_get_contents("$d/toy.skein"));
        check(Skein\Llm\FileRecipe::requires("$d/future.skein") === '99.0.0' && Skein\Llm\FileRecipe::requires("$d/toy.skein") === null, 'requires()');
        try { load("$d/toy.gguf", recipe: "$d/future.skein"); check(false, 'no error'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'requires Skein 99.0.0'), $e->getMessage()); }
        try { load("$d/toy.gguf"); check(false, 'no error'); } catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'toyarch') && str_contains($e->getMessage(), 'recipe'), $e->getMessage()); }
        $m = load("$d/toy.gguf", project: P(), recipe: "$d/toy.skein");
        check($m instanceof Skein\models\RecipeLM && $m->config['vocab_size'] === $V && $m->config['attention']['head_count'] === 2 && $m->config['model_type'] === 'toyarch', json_encode($m->config));
        $next = function (int $tok) use ($emb, $out, $V, $H) {
            $best = 0; $bv = -INF;
            for ($r = 0; $r < $V; $r++) { $s = 0.0; for ($c = 0; $c < $H; $c++) $s += $emb[$tok * $H + $c] * $out[$r * $H + $c]; if ($s > $bv) { $bv = $s; $best = $r; } }
            return $best;
        };
        $want = []; $t = 3;
        for ($i = 0; $i < 5; $i++) { $t = $next($t); $want[] = $t; }
        $got = iterator_to_array((new Skein\models\Generator($m, 16, ['backend' => 'reference']))->generate([2, 3], 5), false);
        check($got === $want, json_encode($got) . ' against ' . json_encode($want));
    } finally { rm_dir($d); }
});

t('archs round 11: models/llm/llama.skein, the dense decoder as a recipe alone, gives the Llama class\'s greedy tokens on the tiny Llama (a model.skein next to the weights); rotary scaling is refused with a message, not run wrong', function () {
    $greedy = fn(Skein\models\CausalLM $m) => iterator_to_array((new Skein\models\Generator($m, 16, ['backend' => 'reference']))->generate([5, 17, 3], 6), false);
    $want = $greedy(load(__DIR__ . '/data/llama-tiny', project: P(), slots: 1));
    $d = sys_get_temp_dir() . '/rl' . getmypid(); @mkdir($d);
    foreach (['config.json', 'model.safetensors'] as $f) copy(__DIR__ . "/data/llama-tiny/$f", "$d/$f");
    copy(dirname(__DIR__, 4) . '/models/llm/llama.skein', "$d/model.skein");
    try {
        $m = load($d, project: P());
        check($m instanceof Skein\models\RecipeLM, get_class($m));
        check($greedy($m) === $want, json_encode($greedy($m)) . ' against the class ' . json_encode($want));
        $c = json_decode(file_get_contents("$d/config.json"), true);
        $c['rope_scaling'] = ['rope_type' => 'llama3', 'factor' => 8.0, 'low_freq_factor' => 1.0, 'high_freq_factor' => 4.0, 'original_max_position_embeddings' => 8192];
        file_put_contents("$d/config.json", json_encode($c));
        try { $greedy(load($d, project: P())); check(false, 'no error'); } catch (Throwable $e) { check(str_contains($e->getMessage(), 'rotary scaling'), $e->getMessage()); }
        unset($c['rope_scaling']); $c['rope_parameters']['rope_type'] = 'llama3';   // (newer configs: the scaling in rope_parameters)
        file_put_contents("$d/config.json", json_encode($c));
        try { $greedy(load($d, project: P())); check(false, 'no error'); } catch (Throwable $e) { check(str_contains($e->getMessage(), 'rotary scaling'), $e->getMessage()); }
    } finally { rm_dir($d); }
});
