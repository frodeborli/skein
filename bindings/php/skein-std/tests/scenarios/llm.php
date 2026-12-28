<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* scenarios a and b: a tiny LLM (llama-tiny: attention; qwen3_5-tiny: gated delta-net layers) generating, serving a batch of mixed lengths,
 * saved and loaded again; against the reference backend and transformers' logits (expected.json). */
require_once __DIR__ . '/lib.php';
use Buffers\{Buffer, DType};
use Skein\models\Generator;
use function Skein\models\load;

function sc_llm(string $name, array $max): array
{
    $dir = SC_DIR . "/data/$name";
    $exp = json_decode(file_get_contents("$dir/expected.json"), true);
    $dev = sc_device();
    $p = sc_project();
    $high = ['matmulPrecision' => 'high'];   // (Float32 products on the card, as ModelsTest)
    $ref = Skein\internal\reference();

    $tokens = function (Generator $g, array $prompt, int $n, array $sampling = []) { $g->reset(); return iterator_to_array($g->generate($prompt, $n, $sampling), false); };
    $prompts = [[5], [17, 3], [42, 8, 99], [1, 23, 5, 17, 3], [9, 8, 7, 6, 5, 4, 3, 2], [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]];
    $m = load($dir, DType::Float32, project: $p, settings: $high);
    $g = new Generator($m, 64, ['backend' => 'ggml', 'device' => $dev]);
    $gb = new Generator(load($dir, DType::Float32, project: $p, slots: 6, settings: $high), 64, ['backend' => 'ggml', 'device' => $dev]);   // (a pool of slots serves the batch)
    $r = new Generator(load($dir, DType::Float32, project: $ref), 64, ['backend' => 'reference']);

    // 1. the model's own numbers: transformers' logits after the fixture's tokens, every greedy token
    $greedy = [];
    foreach ($exp['tokens'] as $i => $t) { if ($i === count($exp['tokens']) - 1) $g->step($t, true); else $greedy[] = $g->step($t); }
    close(flat($g->logits()), $exp['last_logits'], 2e-3, "$name last logits");
    check($greedy === array_slice($exp['argmax'], 0, count($greedy)), "$name greedy against transformers: " . json_encode($greedy));
    sc_phase("$name load+first steps", $max[0]);

    // 2. generation against the reference backend, then steady: the same again compiles nothing and moves no weights
    $want = [];
    foreach ($prompts as $k => $pr) $want[$k] = $tokens($r, $pr, 10);
    $got = [];
    foreach ($prompts as $k => $pr) $got[$k] = $tokens($g, $pr, 10);
    check($got === $want, "$name generate() against the reference: " . json_encode($got) . ' want ' . json_encode($want));
    sc_phase("$name generate, 6 lengths", $max[1]);
    $steps = [];
    foreach ($prompts as $k => $pr) { $t0 = hrtime(true); $again = $tokens($g, $pr, 10); $steps[] = (hrtime(true) - $t0) / 1e9 / (count($pr) + 10); check($again === $got[$k], "$name generate() again: other tokens for prompt $k"); }
    sc_phase("$name generate again (steady)", 0);
    [$in, $out] = sc_copies($p, $g->graph());
    check($in <= 8 && $out <= 4, "$name steady step: $in input copies, $out result reads (tokens and positions in, one result out; no weights)");

    // 3. a batch of mixed lengths served together is each prompt alone
    $batch = [];
    foreach ($gb->generateBatch($prompts, 10) as $toks) foreach ($toks as $k => $t) $batch[$k][] = $t;
    ksort($batch);
    check($batch === $want, "$name generateBatch() of mixed lengths: " . json_encode($batch) . ' want ' . json_encode($want));
    $batch2 = [];
    foreach ($gb->generateBatch($prompts, 10) as $toks) foreach ($toks as $k => $t) $batch2[$k][] = $t;
    ksort($batch2);
    check($batch2 === $batch, "$name generateBatch() again");
    sc_phase("$name batch of 6 lengths + again", $max[2]);

    // 4. the same seed, the same tokens (sampling), two sampled runs and a different seed differs somewhere
    $s1 = $tokens($g, $prompts[3], 12, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 11]);
    $s2 = $tokens($g, $prompts[3], 12, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 11]);
    check($s1 === $s2, "$name the same seed: " . json_encode([$s1, $s2]));
    $s3 = $tokens($g, $prompts[3], 12, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 12]);
    check($s3 !== $s1 || $s1 !== $tokens($g, $prompts[3], 12, ['temperature' => 1.5, 'top_p' => 0.95, 'seed' => 13]), "$name the seed does not matter");
    sc_phase("$name sampled", $max[3]);

    // 5. save and load again: the weights as a safetensors file beside the config; the model made from it gives the same tokens and logits
    $tmp = sys_get_temp_dir() . '/sc-' . $name . '-' . getmypid();
    @mkdir($tmp);
    try {
        copy("$dir/config.json", "$tmp/config.json");
        $w = [];
        foreach ($m->weights->names() as $n) $w[$n] = $m->weights->stored($n);
        Skein\safetensors\save($w, "$tmp/model.safetensors");
        $g2 = new Generator(load($tmp, DType::Float32, project: $p, settings: $high), 64, ['backend' => 'ggml', 'device' => $dev]);
        foreach ($prompts as $k => $pr) check($tokens($g2, $pr, 10) === $want[$k], "$name reloaded model, prompt $k");
        $last = function (Generator $x) use ($exp) { $x->reset(); foreach ($exp['tokens'] as $i => $t) { if ($i === count($exp['tokens']) - 1) $x->step($t, true); else $x->step($t); } return flat($x->logits()); };
        check($last($g2) === $last($g), "$name reloaded model: logits not bit-identical to the saved one's");
    } finally { array_map('unlink', glob("$tmp/*")); @rmdir($tmp); }
    sc_phase("$name reloaded", $max[4]);
    unset($g2);

    // 6. the speed of a step (a token through the step graph, steady) for the baseline
    $g->reset();
    $g->step(5);
    $ts = [];
    for ($i = 0; $i < 12; $i++) { $t0 = hrtime(true); $g->step(3 + $i); $ts[] = (hrtime(true) - $t0) / 1e9; }
    return ['step' => sc_median($ts), 'generate' => sc_median($steps)];
}

sc('a-llama-tiny', fn() => sc_llm('llama-tiny', [18, 4, 3, 46, 10]));
sc('b-qwen3_5-tiny', fn() => sc_llm('qwen3_5-tiny', [18, 4, 3, 46, 10]));
