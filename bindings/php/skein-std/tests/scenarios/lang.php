<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* scenario e: SkeinLang recipes as models. A model.skein next to the weights is the model (models/llm/llama.skein, qwen3_5.skein): on the scenario's
 * device it gives the classes' greedy tokens, a second run compiles nothing; and an operation libskein cannot do is an Error with its status as the code
 * (a graph with a callback cannot be saved), not a ValueError. */
require_once __DIR__ . '/lib.php';
use Skein\models\Generator;
use function Skein\models\load;

sc('e-recipes', function () {
    $dev = sc_device();
    $p = sc_project();
    $prompts = [[5, 17, 3], [9, 8, 7, 6, 5, 4]];
    $ts = [];
    foreach (['llama' => 'llama-tiny', 'qwen3_5' => 'qwen3_5-tiny'] as $recipe => $name) {
        $d = sys_get_temp_dir() . "/sc-recipe-$recipe-" . getmypid(); @mkdir($d);
        try {
            foreach (['config.json', 'model.safetensors'] as $f) copy(SC_DIR . "/data/$name/$f", "$d/$f");
            copy(SC_ROOT . "/models/llm/$recipe.skein", "$d/model.skein");
            $cls = new Generator(load(SC_DIR . "/data/$name", project: $p, settings: ['matmulPrecision' => 'high']), 32, ['backend' => 'ggml', 'device' => $dev]);
            $m = load($d, project: $p, settings: ['matmulPrecision' => 'high']);
            check($m instanceof Skein\models\RecipeLM, "$recipe: " . get_class($m));
            $g = new Generator($m, 32, ['backend' => 'ggml', 'device' => $dev]);
            foreach ($prompts as $k => $pr) {
                $cls->reset(); $g->reset();
                $want = iterator_to_array($cls->generate($pr, 8), false);
                $got = iterator_to_array($g->generate($pr, 8), false);
                check($got === $want, "$recipe recipe, prompt $k: " . json_encode($got) . ' want the class\'s ' . json_encode($want));
            }
            sc_phase("$recipe recipe generates", 17);
            foreach ($prompts as $pr) { $g->reset(); iterator_to_array($g->generate($pr, 8), false); }
            sc_phase("$recipe recipe again (steady)", 0);
            $x = [];
            for ($i = 0; $i < 5; $i++) { $g->reset(); $t0 = hrtime(true); iterator_to_array($g->generate($prompts[0], 16), false); $x[] = (hrtime(true) - $t0) / 1e9 / 19; }
            $ts["$recipe-step"] = sc_median($x);
        } finally { array_map('unlink', glob("$d/*")); @rmdir($d); }
    }
    // an operation that cannot be done is an Error, not a bad value
    $cb = Skein\Expression::of(new Skein\Input('x', Buffers\DType::Float32, [1]), fn(Buffers\Tensor $t) => $t);
    $f = sys_get_temp_dir() . '/sc-cb-' . getmypid() . '.skein';
    try { Skein\save(new Skein\Graph(['y' => new Skein\Sum($cb)]), $f); throw new RuntimeException('a graph with a callback was saved'); }
    catch (Throwable $e) {
        check($e instanceof Error && !($e instanceof ValueError) && $e->getCode() === Skein\E_UNSUPPORTED, 'save() of a graph with a callback: ' . get_class($e) . ' code ' . $e->getCode() . ': ' . $e->getMessage());
    } finally { @unlink($f); }
    return $ts;
});
