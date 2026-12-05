<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * php gguf_prompts.php <model.gguf> > prompts.json: prompts.py's file (the prompts of the general benchmarks as token ids), tokenized with the GGUF's own
 * tokenizer (Skein\\tokenizers\\Tokenizer::fromGguf) for models that have no Hugging Face directory to hand. The ids go to every contender as ids, so the
 * comparison against llama.cpp is of the numerics whatever the tokenizer does with the text.
 */
require (getenv('SKEIN_STD') ?: __DIR__ . '/../../../bindings/php/skein-std') . '/vendor/autoload.php';
$tok = (new Skein\gguf\Weights($argv[1]))->tokenizer();
$bos = array_slice($tok->encode('x', true), 0, count($tok->encode('x', true)) - count($tok->encode('x', false)));
$ids = $tok->encode(substr(file_get_contents(getenv('HOME') . '/data/tinyshakespeare.txt'), 0, 400000));
$cut = fn(int $off, int $n) => array_merge($bos, array_slice($ids, $off, $n - count($bos)));
$greedy = json_decode(<<<'J'
["The history of the Hanseatic League begins in the twelfth century, when merchants from Lübeck","<?php\n// A function that returns the n-th Fibonacci number, iteratively, with a docblock\nfunction fib(int $n): int\n{\n","Det var en mørk og stormfull natt på Vestlandet. Fiskerne i den lille bygda hadde","Theorem. Every bounded monotone sequence of real numbers converges.\n\nProof. Let","{\"users\": [{\"id\": 1, \"name\": \"Ada\", \"roles\": [\"admin\"]}, {\"id\": 2, \"name\":","Q: Why is the sky blue during the day but red at sunset?\nA:","def quicksort(xs):\n    \"\"\"Sort a list with quicksort and return a new list.\"\"\"\n","Recipe: classic French onion soup. Ingredients: six large yellow onions, butter,"]
J, true);
echo json_encode(['bos' => $bos, 'decode' => array_map(fn($k) => $cut(1000 * $k, 128), range(0, 31)), 'p512' => $cut(50000, 512), 'p4096' => $cut(60000, 4096),
    'greedy' => array_map(fn($p) => $tok->encode($p, true), $greedy)]);
